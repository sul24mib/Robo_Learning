#!/bin/bash
# Run this ONCE on Turing to set up the environment

conda create -n rl-agent python=3.8 -y
conda activate rl-agent

pip install "pip<24.1"
pip install "setuptools==65.5.0" "wheel==0.38.4"
pip install numpy matplotlib pyyaml
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install gym==0.21.0
pip install pybullet==3.2.6
pip install "imageio[ffmpeg]"

echo "Setup complete!"
