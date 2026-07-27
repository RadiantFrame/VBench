#!/bin/bash

# set -e

######################################## SET CUDA ENV ########################################
echo "=== CUDA environment set ==="

CUDA_DIR=/usr/local/cuda-12.8

export LD_LIBRARY_PATH=${CUDA_DIR}/lib64:${LD_LIBRARY_PATH}

export CUDA_HOME=${CUDA_DIR}

export PATH=${CUDA_DIR}/bin:${PATH}

echo $(nvcc -V)

######################################## CREATE CONDA ENV ########################################
echo "=== Creating Conda Environment ==="

source /data/anaconda3/bin/activate

conda create -n vbench python=3.10.20 -y \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/ \
    --override-channels
conda activate vbench
# 从 PyTorch 2.6 起，PyPI 上的默认 torch wheel 已经自带 CUDA 支持（不再像老版本那样是纯 CPU 版）
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128 \
    -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
pip install -r requirements.txt --index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip install --no-build-isolation 'detectron2@git+https://github.com/facebookresearch/detectron2.git'

######################################## SET HUGGINGFACE ENV ########################################
echo "=== Setting HuggingFace Environment ==="

export HF_ENDPOINT=https://hf-mirror.com

# HF Token: pass via environment variable (e.g. export HF_TOKEN=your_token)
# or uncomment the line below with your actual token
# export HF_TOKEN=your_hf_token_here