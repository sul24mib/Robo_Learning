#!/bin/bash
#SBATCH -A rbe577
#SBATCH -p academic
#SBATCH --job-name=a3c_kuka
#SBATCH --output=a3c_train_%j.out
#SBATCH --error=a3c_train_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=gpu:1

# Load conda
source ~/.bashrc
conda activate rl-agent

# Run training
cd $SLURM_SUBMIT_DIR
python main.py
