#!/bin/bash
# Run this ONCE on Turing (a login node is fine) to build the conda env.
# ssh <user>@turing.wpi.edu   then   cd Project4 && bash cluster/02_setup_env.sh

set -e

# load Turing modules (conda and CUDA)
module load miniconda3 2>/dev/null || module load python 2>/dev/null || true
module load cuda 2>/dev/null || true

# create the env
if ! conda env list 2>/dev/null | grep -q '^robomimic_env'; then
    conda create -n robomimic_env python=3.8 -y
fi

source activate robomimic_env

# PyTorch 2.0.0 + CUDA 11.8 (matches PDF guidance for linux+GPU)
pip install --upgrade pip
pip install torch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 \
    --index-url https://download.pytorch.org/whl/cu118

# robosuite and robomimic from the local clones (same versions as your Mac)
cd robosuite && pip install -r requirements.txt && pip install -e . && cd ..
cd robomimic && pip install -e . && cd ..

# imageio-ffmpeg for rollout videos; system ffmpeg already lives in conda env if needed
pip install imageio-ffmpeg==0.4.9

# headless MuJoCo rendering on linux clusters
grep -q "MUJOCO_GL" ~/.bashrc || echo 'export MUJOCO_GL=egl' >> ~/.bashrc

echo
python -c "import torch; print('torch', torch.__version__, 'cuda_available=', torch.cuda.is_available())"
python -c "import robomimic; print('robomimic OK')"
python -c "import robosuite; print('robosuite OK')"

echo
echo "Env ready. Submit a job with:  sbatch cluster/03_bc_train.slurm"
