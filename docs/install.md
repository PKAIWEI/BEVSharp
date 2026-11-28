# Installation

Use Linux and Python 3.10 with an NVIDIA GPU. The A3 experiments used PyTorch 2.6.0, torchvision 0.21.0, CUDA 12.4, MMCV 1.6.2, MMDetection 2.28.2, MMDetection3D 1.0.0rc6, and PyTorch Lightning 1.9.5. To reuse that environment, activate it and run from this repository:

```bash
python -m pip install --no-deps -e .
```

## Set up a new environment

```bash
conda create -n bevsharp python=3.10 -y
conda activate bevsharp
python -m pip install "setuptools>=77,<81" wheel ninja
```

To target the H100 reference stack, install the CUDA 12.4 PyTorch wheels. Build MMCV with a matching CUDA toolkit and the edits below for the newer PyTorch headers and C++ standard:

```bash
export CUDA_HOME=/usr/local/cuda-12.4  # Set this to the installed toolkit
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=9.0        # H100; adjust for other GPUs
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt

build_root=$(mktemp -d)
git clone --depth 1 --branch v1.6.2 https://github.com/open-mmlab/mmcv.git "$build_root/mmcv"
sed -i 's/-std=c++14/-std=c++17/g' "$build_root/mmcv/setup.py"
sed -i 's|<THC/THCAtomics.cuh>|<ATen/cuda/Atomic.cuh>|' \
  "$build_root/mmcv/mmcv/ops/csrc/pytorch/cuda/ms_deform_attn_cuda.cu"
MMCV_WITH_OPS=1 FORCE_CUDA=1 MAX_JOBS=4 python -m pip install --no-build-isolation "$build_root/mmcv"
```

For the 0.8 m presets on GPUs supported by the older CUDA 11.7 stack, an alternative is the OpenMMLab prebuilt MMCV 1.7.0 wheel. In a separate Python 3.10 environment, use these commands in place of the H100 setup above:

```bash
export CUDA_HOME=/usr/local/cuda-11.7  # Set this to the installed toolkit
export PATH="$CUDA_HOME/bin:$PATH"
python -m pip install torch==1.13.1 torchvision==0.14.1 \
  --index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements.txt
python -m pip install --only-binary=mmcv-full mmcv-full==1.7.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/index.html
```

For either stack, install MMDetection3D after PyTorch and MMCV. The two runtime requirement edits match the reference environment and allow the versions in `requirements.txt`:

```bash
mmdet3d_build=$(mktemp -d)
git clone --depth 1 --branch v1.0.0rc6 https://github.com/open-mmlab/mmdetection3d.git "$mmdet3d_build"
sed -i -e 's/^networkx>=2.2,<2.3$/networkx>=2.8,<3/' \
  -e 's/^numba==0.53.0$/numba>=0.59,<0.60/' "$mmdet3d_build/requirements/runtime.txt"
FORCE_CUDA=1 MAX_JOBS=4 python -m pip install --no-build-isolation "$mmdet3d_build"
python -m pip install --no-deps -e .
python -c 'from mmcv.ops import DeformConv2d; from mmdet3d.models import build_neck; from numba import cuda; assert cuda.is_available()'
python -m bevsharp --help
```

The CUDA toolkit supplies the compiler for OpenMMLab operators and the NVVM libraries for evaluation. BEVSharp's bilinear pooling uses PyTorch and requires no separate extension. Training initializes the image backbone from ImageNet weights; torchvision downloads the weights to its cache when needed. Load only checkpoints you trust.
