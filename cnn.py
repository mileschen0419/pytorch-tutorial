def train_pytorch_model(parameters):
    import logging
    import os
    import glob

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.data import DistributedSampler
    from torchvision import datasets, transforms

    logging.basicConfig(
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
        level=logging.INFO,
    )

    # 创建PyTorch CNN模型
    class Net(nn.Module):
        def __init__(self):
            super(Net, self).__init__()
            self.conv1 = nn.Conv2d(1, 20, 5, 1)
            self.conv2 = nn.Conv2d(20, 50, 5, 1)
            self.fc1 = nn.Linear(4 * 4 * 50, 500)
            self.fc2 = nn.Linear(500, 10)

        def forward(self, x):
            x = F.relu(self.conv1(x))
            x = F.max_pool2d(x, 2, 2)
            x = F.relu(self.conv2(x))
            x = F.max_pool2d(x, 2, 2)
            x = x.view(-1, 4 * 4 * 50)
            x = F.relu(self.fc1(x))
            x = self.fc2(x)
            return F.log_softmax(x, dim=1)

    # 如果GPU可用，使用nccl分布式后端。否则，使用gloo分布式后端。
    if torch.cuda.is_available():
        device = "cuda"
        backend = "nccl"
    else:
        device = "cpu"
        backend = "gloo"

    logging.info(f"使用设备: {device}, 后端: {backend}")

    # 设置PyTorch DDP。分布式环境将由Training Operator自动设置。
    dist.init_process_group(backend=backend)
    Distributor = torch.nn.parallel.DistributedDataParallel
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    rank = dist.get_rank()

    logging.info(
        "分布式训练 - 世界大小: {}, 排名: {}, 本地排名: {}".format(
            dist.get_world_size(),
            rank,
            local_rank,
        )
    )

    # 将模型附加到正确的设备
    device = torch.device(f"{device}:{local_rank}")
    model = Net().to(device)
    model = Distributor(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.5)

    # 获取学习率调度器（可选）
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    # 定义checkpoint保存路径
    checkpoint_dir = parameters.get("CHECKPOINT_DIR", "/tmp/checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # 初始化训练状态
    start_epoch = 0
    global_step = 0
    best_loss = float('inf')

    # 加载checkpoint的函数
    def load_checkpoint(checkpoint_path=None):
        nonlocal start_epoch, global_step, best_loss

        # 如果没有指定checkpoint路径，则查找最新的checkpoint
        if checkpoint_path is None:
            checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "checkpoint_*.pt"))
            if not checkpoint_files:
                logging.info("未找到checkpoint，从头开始训练")
                return None

            # 按修改时间排序，获取最新的checkpoint
            checkpoint_files.sort(key=os.path.getmtime, reverse=True)
            checkpoint_path = checkpoint_files[0]

        try:
            # 加载checkpoint到CPU，然后移动到正确的设备
            checkpoint = torch.load(checkpoint_path, map_location='cpu')

            # 加载模型状态
            if hasattr(model, 'module'):
                model.module.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint['model_state_dict'])

            # 加载优化器状态
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            # 加载学习率调度器状态（如果有）
            if 'scheduler_state_dict' in checkpoint and scheduler is not None:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            # 恢复训练状态
            start_epoch = checkpoint['epoch'] + 1
            global_step = checkpoint.get('global_step', 0)
            best_loss = checkpoint.get('best_loss', float('inf'))

            logging.info(f"从checkpoint恢复: {checkpoint_path}")
            logging.info(f"恢复训练: epoch={start_epoch}, global_step={global_step}, best_loss={best_loss}")

            return checkpoint
        except Exception as e:
            logging.warning(f"加载checkpoint失败: {e}")
            return None

    # 保存checkpoint的函数
    def save_checkpoint(epoch, batch_idx, loss, is_best=False, is_final=False):
        checkpoint_name = f"checkpoint_epoch_{epoch}_batch_{batch_idx}.pt"
        if is_best:
            checkpoint_name = f"best_{checkpoint_name}"
        if is_final:
            checkpoint_name = f"final_{checkpoint_name}"

        checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)

        # 准备checkpoint数据
        checkpoint = {
            'epoch': epoch,
            'batch_idx': batch_idx,
            'global_step': global_step,
            'best_loss': best_loss,
            'model_state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
            'loss': loss,
            'parameters': parameters,  # 保存训练参数
        }

        # 保存checkpoint
        torch.save(checkpoint, checkpoint_path)

        # 同时保存最新的checkpoint副本
        latest_path = os.path.join(checkpoint_dir, "latest_checkpoint.pt")
        torch.save(checkpoint, latest_path)

        logging.info(f"Checkpoint已保存: {checkpoint_path}")

        # 删除旧的checkpoint（保留最新的N个）
        keep_last_n = parameters.get("KEEP_LAST_N_CHECKPOINTS", 5)
        checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "checkpoint_*.pt"))
        checkpoint_files = [f for f in checkpoint_files if "best_" not in f and "final_" not in f]

        if len(checkpoint_files) > keep_last_n:
            checkpoint_files.sort(key=os.path.getmtime)
            files_to_remove = checkpoint_files[:-keep_last_n]
            for f in files_to_remove:
                os.remove(f)
                logging.debug(f"删除旧的checkpoint: {f}")

        return checkpoint_path

    # 只在rank 0进程上加载checkpoint
    if rank == 0:
        # 检查是否应该从checkpoint恢复
        if parameters.get("RESUME_FROM_CHECKPOINT", False):
            load_checkpoint()

        # 广播起始epoch给所有进程
        start_epoch_tensor = torch.tensor([start_epoch], device=device)
        dist.broadcast(start_epoch_tensor, src=0)
        start_epoch = start_epoch_tensor.item()
    else:
        # 非rank 0进程等待广播
        start_epoch_tensor = torch.tensor([0], device=device)
        dist.broadcast(start_epoch_tensor, src=0)
        start_epoch = start_epoch_tensor.item()

    # 获取Fashion MNIST数据集
    dataset = datasets.FashionMNIST(
        "./data",
        train=True,
        download=True,
        transform=transforms.Compose([transforms.ToTensor()]),
    )

    # 每个PyTorchJob worker获取数据集的分布式采样器
    train_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=int(parameters.get("BATCH_SIZE", 128)),
        sampler=DistributedSampler(dataset),
    )

    # 开始训练
    logging.info(f"开始训练 - 排名: {rank}. 世界大小: {dist.get_world_size()}")

    num_epochs = int(parameters["NUM_EPOCHS"])
    save_every_n_batches = parameters.get("SAVE_EVERY_N_BATCHES", 100)

    for epoch in range(start_epoch, num_epochs):
        model.train()

        # 设置采样器的epoch以确保每个epoch的shuffle不同
        train_loader.sampler.set_epoch(epoch)

        for batch_idx, (data, target) in enumerate(train_loader):
            # 更新全局步数
            global_step += 1

            # 将张量附加到设备
            data = data.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()

            # 定期保存checkpoint
            if (global_step % save_every_n_batches == 0) and (rank == 0):
                save_checkpoint(epoch, batch_idx, loss.item())

                # 检查是否为最佳模型
                if loss.item() < best_loss:
                    best_loss = loss.item()
                    save_checkpoint(epoch, batch_idx, loss.item(), is_best=True)

            if batch_idx % 10 == 0 and rank == 0:
                logging.info(
                    "训练轮次: {} [{}/{} ({:.0f}%)] 损失={:.4f}".format(
                        epoch,
                        batch_idx * len(data),
                        len(train_loader.dataset),
                        100.0 * batch_idx / len(train_loader),
                        loss.item(),
                    )
                )

        # 每个epoch结束时保存checkpoint
        if rank == 0:
            save_checkpoint(epoch, len(train_loader) - 1, loss.item())

        # 更新学习率调度器
        if scheduler is not None:
            scheduler.step()

    # 训练结束时保存最终模型
    if rank == 0:
        # 保存最终checkpoint
        save_checkpoint(num_epochs - 1, len(train_loader) - 1, loss.item(), is_final=True)

        # 保存纯模型文件（便于部署）
        model_path = os.path.join(checkpoint_dir, "model_final.pth")
        if hasattr(model, 'module'):
            torch.save(model.module.state_dict(), model_path)
        else:
            torch.save(model.state_dict(), model_path)

        logging.info(f"最终模型已保存: {model_path}")
        logging.info("训练完成")


if __name__ == "__main__":
    import os

    os.environ["RANK"] = "0"
    os.environ["LOCAL_RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "1234"

    # 本地训练参数
    training_parameters = {
        "NUM_EPOCHS": "3",
        "BATCH_SIZE": "128",
        "CHECKPOINT_DIR": "./checkpoints",
        "RESUME_FROM_CHECKPOINT": False,  # 是否从checkpoint恢复训练
        "SAVE_EVERY_N_BATCHES": 50,  # 每50个batch保存一次checkpoint
        "KEEP_LAST_N_CHECKPOINTS": 3,  # 保留最新的3个checkpoint
    }

    # 在Notebook中本地训练模型
    train_pytorch_model(training_parameters)