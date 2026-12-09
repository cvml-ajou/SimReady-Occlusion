#!/bin/bash
# 01 전용 Amodal3R 수동 설치 v2 (env: amodal3r, 검증된 스택 조합)
set -x
eval "$(conda shell.bash hook)"
conda activate amodal3r || exit 1
which python; python -V
export CUDA_HOME=/usr/local/cuda-12.2
export PATH=$CUDA_HOME/bin:$PATH
# LD_LIBRARY_PATH에 cuda-12.2 넣지 않음 (libnvJitLink 충돌 방지)

pip install -q torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121 || exit 2
pip install -q numpy==1.26.4
pip install -q pillow imageio imageio-ffmpeg tqdm easydict opencv-python-headless scipy ninja rembg onnxruntime trimesh open3d xatlas pyvista pymeshfix igraph transformers
pip install -q git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
pip install -q xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu121
pip install -q spconv-cu120
pip install -q kaolin -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html
pip install -q git+https://github.com/NVlabs/nvdiffrast.git --no-build-isolation
pip install -q numpy==1.26.4   # kaolin 뒤 재고정
python -c "import torch,xformers,spconv,kaolin,nvdiffrast; print('STACK_OK', torch.__version__, torch.cuda.is_available())" || exit 3
echo "DONE_AMODAL3R_INSTALL_V2"
