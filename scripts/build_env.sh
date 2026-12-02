#!/bin/bash
# Build the dpsych conda env (compute node only). Calls env binaries directly (conda activate is broken here).
set -eux
source /coc/flash10/ksingara3/miniconda3/etc/profile.d/conda.sh
E=/coc/flash10/ksingara3/miniconda3/envs/dpsych
[ -x $E/bin/python ] || conda create -y -p $E python=3.11 pip
$E/bin/python -m pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
$E/bin/python -m pip install --no-cache-dir numpy scipy pandas matplotlib seaborn h5py scikit-learn tqdm pyyaml diffusers transformers accelerate pypdf pytest "cmake>=3.28" ninja pybind11
# public Cobweb (the package cobweb-psych imports: cobweb.cobweb_discrete / cobweb.cobweb_continuous)
PATH=$E/bin:$PATH $E/bin/python -m pip install --no-cache-dir "git+https://github.com/Teachable-AI-Lab/cobweb.git" || echo "COBWEB_PUBLIC_INSTALL_FAILED"
$E/bin/python -c "import torch, diffusers, scipy; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
$E/bin/python -c "from cobweb.cobweb_discrete import CobwebDiscreteTree; from cobweb.cobweb_continuous import CobwebContinuousTree; print('cobweb OK')" || echo "COBWEB_IMPORT_FAILED"
