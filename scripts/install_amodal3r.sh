#!/bin/bash
# 01 전용 Amodal3R 설치 (env: amodal3r). 02와 완전 분리.
source /home/psh/miniconda3/etc/profile.d/conda.sh
export CUDA_HOME=/usr/local/cuda-12.2
export PATH=$CUDA_HOME/bin:$PATH
# 주의: cuda-12.2를 LD_LIBRARY_PATH에 넣지 않음 (torch cu12x libnvJitLink 충돌 방지)
cd /ssd/shpark/01_sim-occ/Amodal3R
. ./setup.sh --new-env --basic --xformers --spconv --kaolin --nvdiffrast --diffoctreerast --mipgaussian
echo "SETUP_RC=$?"
conda activate amodal3r
python -c "import torch; print('torch', torch.__version__, torch.cuda.is_available())"
echo "DONE_AMODAL3R_INSTALL"
