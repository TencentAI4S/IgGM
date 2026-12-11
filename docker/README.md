# IgGM Docker

This directory contains the Docker recipe for [IgGM](https://github.com/TencentAI4S/IgGM),
a generative foundation model for antibody design.

The image installs a modern PyTorch stack on top of an
`nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04` base, plus the PyTorch Geometric
CUDA extensions, scientific / structural-biology libraries (OpenMM, BioPython,
prody, ...), `logomaker`, and `abnumber` (antibody numbering for humanization).

## Default stack

| Component          | Version                    |
| ------------------ | -------------------------- |
| OS                 | Ubuntu 22.04               |
| CUDA / cuDNN       | 12.4.1 / cuDNN 9 (devel)   |
| Python             | 3.11                       |
| PyTorch            | 2.4.1 (`cu124` wheels)     |
| torchvision        | 0.19.1                     |
| PyG (extensions)   | wheels for torch 2.4 + cu124 |

The IgGM source code does not pin any specific PyTorch version, so the stack
above is freely upgradable via build args (see below).

## Requirements

- Docker 20.10+
- NVIDIA Container Toolkit (so `--gpus all` works)
- A GPU with CUDA 12.4 compatible drivers (driver >= 550)

## Build

Run from the repository root:

```bash
docker build --network=host -t iggm:latest -f docker/Dockerfile .
```

### Optional build arguments

| Arg                    | Default                                              | Description                                                  |
| ---------------------- | ---------------------------------------------------- | ------------------------------------------------------------ |
| `PYTHON_VERSION`       | `3.11`                                               | Python version for the conda env                             |
| `TORCH_VERSION`        | `2.4.1`                                              | PyTorch version                                              |
| `TORCHVISION_VERSION`  | `0.19.1`                                             | torchvision version (must match `TORCH_VERSION`)             |
| `TORCH_CUDA_TAG`       | `cu124`                                              | CUDA tag used for the PyTorch wheel index                    |
| `PYG_WHEEL_INDEX`      | `https://data.pyg.org/whl/torch-2.4.0+cu124.html`    | PyG extension wheel index (must match torch + CUDA)          |
| `INSTALL_PYROSETTA`    | `0`                                                  | Set to `1` to install PyRosetta (enables `--relax`)          |
| `PYROSETTA_WHEEL`      | `cp311` ubuntu wheel                                 | PyRosetta wheel URL (change if you change `PYTHON_VERSION`)  |

Example: build with PyRosetta enabled:

```bash
docker build --network=host \
    --build-arg INSTALL_PYROSETTA=1 \
    -t iggm:latest-pyrosetta -f docker/Dockerfile .
```

Example: pin to a different PyTorch / CUDA combo (e.g. PyTorch 2.5 + cu121):

```bash
docker build --network=host \
    --build-arg TORCH_VERSION=2.5.1 \
    --build-arg TORCHVISION_VERSION=0.20.1 \
    --build-arg TORCH_CUDA_TAG=cu121 \
    --build-arg PYG_WHEEL_INDEX=https://data.pyg.org/whl/torch-2.5.0+cu121.html \
    -t iggm:torch2.5 -f docker/Dockerfile .
```

> When changing the PyTorch / CUDA combination, update **both** the PyTorch
> wheel tag and the PyG wheel index together, otherwise the compiled PyG
> extensions will refuse to load.

## Run

Drop into an interactive shell with the `IgGM` conda env already activated:

```bash
docker run --rm -it --gpus all \
    -v $(pwd)/checkpoints:/workspace/IgGM/checkpoints \
    -v $(pwd)/outputs:/workspace/IgGM/outputs \
    iggm:latest
```

Run a one-off design command directly:

```bash
docker run --rm --gpus all \
    -v $(pwd)/checkpoints:/workspace/IgGM/checkpoints \
    -v $(pwd)/outputs:/workspace/IgGM/outputs \
    iggm:latest \
    python design.py \
        --fasta examples/fasta.files.native/8iv5_A_B_G.fasta \
        --antigen examples/pdb.files.native/8iv5_A_B_G.pdb
```

## Notes

- Pretrained weights are downloaded automatically on first run if
  `checkpoints/` is empty. Mount your local `checkpoints/` folder to persist
  them across containers.
- `outputs/`, `checkpoints/`, `__pycache__/` and other local-only artefacts
  are excluded from the build context via [`../.dockerignore`](../.dockerignore).
- The Dockerfile installs PyTorch / PyG / PyRosetta directly from their
  upstream wheel indexes instead of going through `environment.yaml`. This
  keeps the CUDA tag fully under build-arg control. The companion
  [`../environment.yaml`](../environment.yaml) describes the same stack and
  is intended for users who prefer a plain `conda env create` workflow on a
  host machine; the two are kept in sync.
