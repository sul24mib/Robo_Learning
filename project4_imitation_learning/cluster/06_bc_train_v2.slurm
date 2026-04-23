#!/bin/bash
#SBATCH --job-name=pp_can_bc_v2
#SBATCH --partition=short
#SBATCH --time=0-12:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --gres=gpu:1
#SBATCH --constraint="A100|V100|A30|L40S|H100|H200"
#SBATCH --output=logs/bc_v2_%j.out
#SBATCH --error=logs/bc_v2_%j.err

# NOTE: run `mkdir -p logs` from the submission shell BEFORE sbatch —
# Slurm opens the --output file before this script body runs.

set -e
mkdir -p logs

module load miniconda3 2>/dev/null || module load python 2>/dev/null || true
module load cuda 2>/dev/null || true
source activate robomimic_env

export MUJOCO_GL=egl

cd "$SLURM_SUBMIT_DIR"

# v2 tuned hyperparameters
python -c "
import json
p='training_configs/bc_pickplacecan.json'
c=json.load(open(p))
c['train']['cuda']=True
c['train']['batch_size']=100
c['train']['num_epochs']=300
c['experiment']['rollout']['n']=50
c['experiment']['rollout']['rate']=50
c['experiment']['rollout']['horizon']=800
c['experiment']['name']='pickplacecan_bc_v2'
json.dump(c, open(p,'w'), indent=4)
print('BC v2 config: epochs=300, batch=100, horizon=800')
"

yes y | python robomimic/robomimic/scripts/train.py \
    --config training_configs/bc_pickplacecan.json \
    --dataset demos/1776786389_9121668/image_demo.hdf5 \
    --name pickplacecan_bc_v2
