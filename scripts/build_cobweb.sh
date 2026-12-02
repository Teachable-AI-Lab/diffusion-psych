#!/bin/bash
set -ux
source /coc/flash10/ksingara3/miniconda3/etc/profile.d/conda.sh
E=/coc/flash10/ksingara3/miniconda3/envs/dpsych
conda install -y -p $E -c conda-forge eigen
PATH=$E/bin:$PATH CMAKE_PREFIX_PATH=$E Eigen3_DIR=$E/share/eigen3/cmake $E/bin/python -m pip install --no-cache-dir "git+https://github.com/Teachable-AI-Lab/cobweb.git" 2>&1 | tail -40
$E/bin/python -c "from cobweb.cobweb_discrete import CobwebDiscreteTree; from cobweb.cobweb_continuous import CobwebContinuousTree; print('cobweb OK')" || echo COBWEB_IMPORT_FAILED
