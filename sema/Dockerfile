FROM nvidia/cuda:11.8.0-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt update && apt install -y \
    python3 \
    python3-pip \
    git \
    wget \
    vim

RUN python3 -m pip install --break-system-packages \
    jittor \
    numpy
WORKDIR /workspace
