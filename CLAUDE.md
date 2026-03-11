# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a PyTorch tutorial project demonstrating distributed training with Fashion MNIST dataset. The main training script implements distributed data parallel (DDP) training with checkpointing, and there's an example Kubeflow Pipelines component test.

## Common Development Tasks

### Setting Up the Environment

A Python virtual environment is already configured at `.venv/`. To activate it:

```bash
source .venv/bin/activate  # On macOS/Linux
```

If the virtual environment is missing or needs to be recreated:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision kfp  # Install core dependencies
```

### Running the Training Script

The main training script (`main.py`) can be run locally with a single process for testing:

```bash
python main.py
```

This will train a CNN on Fashion MNIST for 3 epochs with default parameters, saving checkpoints to `./checkpoints/`.

For distributed training (multiple processes), set the appropriate environment variables (`RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`). The script is designed to work with PyTorch Distributed Data Parallel (DDP).

### Running Tests

The `tests/` directory contains a Kubeflow Pipelines component test:

```bash
cd tests
python flow.py
```

This compiles a simple "hello world" pipeline to `pipeline.yaml`. It's a demonstration of Kubeflow Pipelines integration.

### Checkpoint Management

Checkpoints are automatically saved to `./checkpoints/` during training. The script manages:
- Latest checkpoint (`latest_checkpoint.pt`)
- Best checkpoints (lowest loss) prefixed with `best_`
- Final model (`model_final.pth`)

Checkpoints are PyTorch state dictionaries containing model, optimizer, scheduler, and training metadata.

## Code Architecture

### `main.py`

The primary training script contains:

- `train_pytorch_model(parameters)`: Main training function that:
  - Accepts a dictionary of training parameters (e.g., `NUM_EPOCHS`, `BATCH_SIZE`, `CHECKPOINT_DIR`, `RESUME_FROM_CHECKPOINT`, etc.)
  - Defines a simple CNN (`Net`) for Fashion MNIST classification
  - Initializes DDP with automatic backend selection (NCCL for GPU, Gloo for CPU)
  - Loads Fashion MNIST dataset with distributed sampling
  - Implements training loop with checkpoint saving every N batches and at epoch boundaries
  - Includes checkpoint loading/resumption functionality (only rank 0 loads, then broadcasts)
  - Saves final model weights separately for deployment

- Training parameters are passed as a dictionary with keys like `NUM_EPOCHS`, `BATCH_SIZE`, `CHECKPOINT_DIR`, etc. Default values are defined in the `if __name__ == "__main__"` block for local testing.

- The script can run standalone (single-process) for local testing, or in a distributed environment when appropriate environment variables are set.

### `tests/flow.py`

A Kubeflow Pipelines component definition that demonstrates how to package the training logic as a pipeline component. It defines a simple `say_hello` component and compiles a pipeline YAML.

### Directory Structure

- `checkpoints/`: Generated checkpoints and final model (not tracked in git)
- `data/`: Fashion MNIST dataset cache (downloaded automatically)
- `tests/`: Kubeflow Pipelines test files
- `.venv/`: Python virtual environment (not tracked in git)

## Key Dependencies

- **PyTorch**: Core deep learning framework
- **TorchVision**: For Fashion MNIST dataset and transforms
- **Kubeflow Pipelines (KFP)**: For pipeline testing (optional)
- Standard Python libraries: `logging`, `os`, `glob`

## Notes

- The training script uses Chinese comments but the code is standard PyTorch.
- The project is configured for PyCharm/IntelliJ IDEA with run configurations for `main.py` and `flow.py`.
- For production distributed training, consider using Kubernetes with PyTorchJob operator (Kubeflow Training Operator).