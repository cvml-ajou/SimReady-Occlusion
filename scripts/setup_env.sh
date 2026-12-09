#!/bin/bash
set -e
export CUDA_HOME=/usr/local/cuda-12.2
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
ENV=sim-occ
source /home/cvml/anaconda3/etc/profile.d/conda.sh
echo "[1/5] create env"
conda create -y -n $ENV python=3.10
echo "[2/5] torch cu121"
conda run -n $ENV pip install --no-input torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
echo "[3/5] setuptools/wheel/ninja"
conda run -n $ENV pip install --no-input setuptools==69.5.1 wheel ninja
echo "[4/5] TripoSR requirements"
conda run -n $ENV pip install --no-input -r TripoSR/requirements.txt
echo "[5/5] sim/render deps"
conda run -n $ENV pip install --no-input pybullet imageio imageio-ffmpeg numpy opencv-python-headless
echo "DONE_SETUP"
