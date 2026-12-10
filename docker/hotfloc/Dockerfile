FROM nvidia/cuda:12.1.1-devel-ubuntu22.04@sha256:7012e535a47883527d402da998384c30b936140c05e2537158c80b8143ee7425

ARG DEBIAN_FRONTEND=noninteractive
ARG DEV_UID=1000
ARG DEV_GID=1000
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=120 \
    CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build git curl ca-certificates bzip2 \
    libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*

RUN curl -fL --retry 3 \
    https://github.com/conda-forge/miniforge/releases/download/25.3.0-3/Miniforge3-25.3.0-3-Linux-x86_64.sh \
    -o /tmp/miniforge.sh && \
    echo '1b57f8cb991982063f79b56176881093abb1dc76d73fda32102afde60585b5a1  /tmp/miniforge.sh' | sha256sum -c - && \
    bash /tmp/miniforge.sh -b -p /opt/conda && rm /tmp/miniforge.sh && \
    /opt/conda/bin/conda create -y -n hotfloc --override-channels -c conda-forge python=3.11 pip && \
    /opt/conda/bin/conda clean -afy

ENV PATH=/opt/conda/envs/hotfloc/bin:/opt/conda/bin:${PATH} \
    CONDA_DEFAULT_ENV=hotfloc CONDA_PREFIX=/opt/conda/envs/hotfloc
RUN python -m pip install --no-cache-dir \
    pip==24.3.1 setuptools==75.8.0 wheel==0.45.1 numpy==1.26.4 ninja==1.11.1.3
RUN python -m pip install --no-cache-dir torch==2.1.1 torchvision==0.16.1 \
    --index-url https://download.pytorch.org/whl/cu121

COPY third_party/HOTFLoc/requirements.txt /opt/hotfloc-build/requirements.txt
COPY docker/hotfloc/constraints.txt /opt/hotfloc-build/constraints.txt
RUN python -m pip install --no-cache-dir -r /opt/hotfloc-build/requirements.txt \
    -c /opt/hotfloc-build/constraints.txt

COPY third_party/HOTFLoc/libs/dwconv /opt/hotfloc-libs/dwconv
COPY third_party/HOTFLoc/libs/geotransformer /opt/hotfloc-libs/geotransformer
RUN python -m pip install --no-cache-dir --no-build-isolation /opt/hotfloc-libs/dwconv
RUN python -m pip install --no-cache-dir --no-build-isolation -e /opt/hotfloc-libs/geotransformer && \
    python -m pip check

# Open3D's binary module links EGL even for point-cloud processing without a GUI.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libegl1 libegl-mesa0 libusb-1.0-0 && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid ${DEV_GID} developer && \
    useradd --uid ${DEV_UID} --gid ${DEV_GID} --create-home --shell /bin/bash developer
COPY docker/hotfloc/bashrc /home/developer/.bashrc
USER developer
WORKDIR /workspace/Multi-Agent-SLAM/third_party/HOTFLoc
ENV PYTHONPATH=/workspace/Multi-Agent-SLAM:/workspace/Multi-Agent-SLAM/third_party/HOTFLoc \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    MPLBACKEND=Agg WANDB_MODE=offline
ENTRYPOINT []
CMD ["sleep", "infinity"]
