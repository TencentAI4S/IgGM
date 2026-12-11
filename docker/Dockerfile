# =============================================================================
# IgGM Docker Image
#
# A Generative Foundation Model for Antibody Design
# Repository: https://github.com/TencentAI4S/IgGM
#
# Default stack: PyTorch 2.4.x + CUDA 12.4 + Python 3.11 (Ubuntu 22.04)
#
# This Dockerfile installs PyTorch + PyG + PyRosetta directly from their
# upstream wheel indexes rather than going through `environment.yaml`. That
# keeps full control over the CUDA tag and lets every version be overridden
# via --build-arg below. The companion `environment.yaml` describes the same
# stack for users who prefer a plain `conda env create` workflow on a host.
#
# Build command (from repo root):
#   docker build --network=host -t iggm:latest -f docker/Dockerfile .
#
# Build with PyRosetta (enables `--relax`):
#   docker build --network=host \
#       --build-arg INSTALL_PYROSETTA=1 \
#       -t iggm:latest-pyrosetta -f docker/Dockerfile .
#
# Run command (interactive, with GPU):
#   docker run --rm -it --gpus all \
#       -v $(pwd)/checkpoints:/workspace/IgGM/checkpoints \
#       -v $(pwd)/outputs:/workspace/IgGM/outputs \
#       iggm:latest
#
# Inside the container, the conda environment "IgGM" is auto-activated and
# the project lives at /workspace/IgGM. You can directly run, e.g.:
#   python design.py --fasta examples/fasta.files.native/8iv5_A_B_G.fasta \
#                    --antigen examples/pdb.files.native/8iv5_A_B_G.pdb
# =============================================================================

# ---- Base image: CUDA 12.4 + cuDNN devel (Ubuntu 22.04) ---------------------
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

# Avoid interactive prompts during apt installs
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

# ---- System dependencies -----------------------------------------------------
# Build toolchain + common utilities + libraries required by scientific
# Python packages (OpenMM, BioPython, prody, matplotlib...).
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone \
    && apt-get update -y \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        git \
        g++ \
        gcc \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        unzip \
        vim \
        wget \
        xz-utils \
    && rm -rf /var/lib/apt/lists/*

# ---- Install Miniforge (conda + mamba, conda-forge by default) --------------
# Miniforge ships with the libmamba solver and points at conda-forge out of
# the box, which is exactly what the IgGM stack needs.
ENV CONDA_DIR=/opt/conda
ENV PATH=${CONDA_DIR}/bin:${PATH}
RUN wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh \
    && bash /tmp/miniforge.sh -b -p ${CONDA_DIR} \
    && rm -f /tmp/miniforge.sh \
    && conda config --set always_yes yes --set changeps1 no \
    && conda config --set channel_priority flexible \
    && conda clean -afy

# ---- CUDA / linker environment ----------------------------------------------
ENV CUDA_HOME="/usr/local/cuda"
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"

# ---- Stack version knobs (override via --build-arg) -------------------------
ARG PYTHON_VERSION=3.11
ARG TORCH_VERSION=2.4.1
ARG TORCHVISION_VERSION=0.19.1
# Wheel index for torch + PyG extensions. Bump together with TORCH_VERSION.
ARG TORCH_CUDA_TAG=cu124
ARG PYG_WHEEL_INDEX=https://data.pyg.org/whl/torch-2.4.0+cu124.html

# ---- Create the "IgGM" conda environment ------------------------------------
# Only Python itself comes from conda here; everything heavy goes through pip
# so we get the exact CUDA-tagged wheels we want.
RUN conda create -n IgGM -y python=${PYTHON_VERSION} pip \
    && conda clean -afy

# Make every subsequent RUN/CMD execute inside the IgGM environment.
SHELL ["conda", "run", "--no-capture-output", "-n", "IgGM", "/bin/bash", "-c"]

# ---- PyTorch (CUDA wheels) --------------------------------------------------
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/${TORCH_CUDA_TAG} \
        torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION}

# ---- PyTorch Geometric + CUDA extensions ------------------------------------
# torch_geometric is pure Python (PyPI). The compiled companion libs
# (pyg_lib / torch_scatter / torch_sparse / torch_cluster / torch_spline_conv)
# must come from the PyG wheel index that matches the torch+CUDA combo above.
RUN pip install --no-cache-dir torch_geometric \
    && pip install --no-cache-dir \
        pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
        -f ${PYG_WHEEL_INDEX}

# ---- Scientific / structural-biology dependencies (conda-forge) -------------
# These pull in compiled libs (OpenMM, libstdc++ runtime, etc.) and are far
# more reliable on conda-forge than on PyPI.
RUN conda install -n IgGM -y -c conda-forge \
        numpy \
        scipy \
        pandas \
        matplotlib \
        seaborn \
        biopython \
        biopandas \
        openmm \
        pdbfixer \
        prody \
        ml-collections \
        pyyaml \
        requests \
        tqdm \
        termcolor \
        h5py \
        pyrootutils \
    && conda clean -afy

# ---- Pure-pip dependencies --------------------------------------------------
# logomaker: sequence logo plots used in the post-processing notebooks.
# einops:    occasionally used in geometric layers.
RUN pip install --no-cache-dir \
        logomaker \
        einops

# ---- ANARCI / abnumber (antibody numbering, required for humanization) ------
# abnumber transitively installs HMMER + ANARCI from the bioconda channel.
RUN conda install -n IgGM -y -c bioconda -c conda-forge abnumber \
    && conda clean -afy

# ---- (Optional) PyRosetta for `--relax` -------------------------------------
# PyRosetta is licensed software and the wheel is large (~1.5 GB), so it is
# disabled by default. Enable it via `--build-arg INSTALL_PYROSETTA=1`.
# The wheel below targets cp311; if you change PYTHON_VERSION you must point
# PYROSETTA_WHEEL at a matching wheel from https://www.pyrosetta.org/downloads
ARG INSTALL_PYROSETTA=0
ARG PYROSETTA_WHEEL=https://west.rosettacommons.org/pyrosetta/release/release/PyRosetta4.Release.python311.ubuntu.wheel/pyrosetta-2025.37+release.df75a9c48e-cp311-cp311-linux_x86_64.whl
RUN if [ "${INSTALL_PYROSETTA}" = "1" ]; then \
        pip install --no-cache-dir "${PYROSETTA_WHEEL}" ; \
    else \
        echo "Skipping PyRosetta install (set --build-arg INSTALL_PYROSETTA=1 to enable)"; \
    fi

# ---- Working directory & project sources ------------------------------------
# Copy sources last so iterating on code does not bust the heavy dep layers.
# `.dockerignore` keeps checkpoints/, outputs/, __pycache__/ etc. out.
WORKDIR /workspace/IgGM
COPY . /workspace/IgGM

# ---- Auto-activate the IgGM environment in interactive shells ---------------
RUN conda init bash \
    && echo "conda activate IgGM" >> /root/.bashrc

# Reset shell so ENTRYPOINT/CMD use the standard /bin/bash form.
SHELL ["/bin/bash", "-c"]

# ---- Default entrypoint -----------------------------------------------------
# Every command runs inside the IgGM env by default. Override on the CLI:
#   docker run ... iggm:latest python design.py ...
# or just drop into bash.
ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "IgGM"]
CMD ["/bin/bash"]
