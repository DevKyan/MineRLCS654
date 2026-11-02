FROM nvidia/cuda:11.7.1-cudnn8-runtime-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive
ENV JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
ENV MINERL_ENV=/opt/minerl-env
ENV PATH=/opt/minerl-env/bin:$PATH
ENV CONDA_DEFAULT_ENV=minerl-2021-py37
ENV DISPLAY=:99
ENV LIBGL_ALWAYS_SOFTWARE=1

RUN apt-get update && apt-get install -y \
    openjdk-8-jdk \
    xvfb \
    x11vnc \
    libgl1 \
    libglu1-mesa \
    libx11-6 \
    libxext6 \
    libxrender1 \
    libsm6 \
    libglib2.0-0 \
    libxi6 \
    libxrandr2 \
    libxxf86vm1 \
    libxtst6 \
    x11-utils \
    x11-xserver-utils \
    xauth \
    mesa-utils \
    libgl1-mesa-dri \
    ca-certificates \
    bash \
    procps \
    && rm -rf /var/lib/apt/lists/*

COPY minerl-2021-py37.tar.gz /tmp/minerl-2021-py37.tar.gz

RUN mkdir -p ${MINERL_ENV} \
    && tar -xzf /tmp/minerl-2021-py37.tar.gz -C ${MINERL_ENV} \
    && ${MINERL_ENV}/bin/conda-unpack \
    && rm /tmp/minerl-2021-py37.tar.gz

WORKDIR /workspace

COPY standalone/ /workspace/standalone/
COPY README.md /workspace/README.md

CMD ["/bin/bash"]
