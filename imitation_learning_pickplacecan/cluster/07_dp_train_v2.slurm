#!/bin/bash
#SBATCH --job-name=pp_can_dp_v2
#SBATCH --partition=short
#SBATCH --time=0-20:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --gres=gpu:1
#SBATCH --constraint="A100|V100|A30|L40S|H100|H200"
#SBATCH --output=logs/dp_v2_%j.out
#SBATCH --error=logs/dp_v2_%j.err

# NOTE: run `mkdir -p logs` from the submission shell BEFORE sbatch —
# Slurm opens the --output file before this script body runs.

set -e
mkdir -p logs training_configs

module load miniconda3 2>/dev/null || module load python 2>/dev/null || true
module load cuda 2>/dev/null || true
source activate robomimic_env

export MUJOCO_GL=egl

cd "$SLURM_SUBMIT_DIR"

# build a DP v2 config from the template (overwrites each run)
python - <<'PY'
import json, os
src='robomimic/robomimic/exps/templates/diffusion_policy.json'
dst='training_configs/dp_pickplacecan_v2.json'
c=json.load(open(src))

c['experiment']['name']='pickplacecan_dp_v2'
c['experiment']['validate']=True
c['experiment']['logging']['log_tb']=True
c['experiment']['rollout']['n']=50
c['experiment']['rollout']['rate']=50
c['experiment']['rollout']['horizon']=800   # v2: 400 -> 800

c['train']['output_dir']=os.path.abspath('training_runs')
c['train']['hdf5_filter_key']='train'
c['train']['hdf5_validation_filter_key']='valid'
c['train']['cuda']=True
c['train']['batch_size']=64                 # v2: 16 -> 64 (match BC compute)
c['train']['num_epochs']=500                # v2: 200 -> 500 (match BC compute)
c['train']['hdf5_cache_mode']='low_dim'
c['train']['action_config']['actions']['normalization']='gaussian'  # v2: min_max -> gaussian
c['train']['hdf5_normalize_obs']=False

c['observation']['modalities']['obs']['low_dim']=[
    'robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos']
c['observation']['modalities']['obs']['rgb']=[
    'agentview_image','robot0_eye_in_hand_image']
c['observation']['encoder']['rgb']={
    'core_class':'VisualCore',
    'core_kwargs':{
        'feature_dimension':64,
        'backbone_class':'ResNet18Conv',
        'backbone_kwargs':{'pretrained':False,'input_coord_conv':False},
        'pool_class':'SpatialSoftmax',
        'pool_kwargs':{'num_kp':32,'learnable_temperature':False,
                       'temperature':1.0,'noise_std':0.0}
    },
    'obs_randomizer_class':None,
    'obs_randomizer_kwargs':{}
}

json.dump(c, open(dst,'w'), indent=4)
print('DP v2 config: epochs=500, batch=64, horizon=800, norm=gaussian')
PY

yes y | python robomimic/robomimic/scripts/train.py \
    --config training_configs/dp_pickplacecan_v2.json \
    --dataset demos/1776786389_9121668/image_demo.hdf5 \
    --name pickplacecan_dp_v2
