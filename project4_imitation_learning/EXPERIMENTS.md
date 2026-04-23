# Experiment Changelog

Tracks every hyperparameter variant run for Project 4.
Task: `PickPlaceCan` · Robot: `Panda` · Dataset: 111 keyboard demos
(`demos/1776786389_9121668/image_demo.hdf5`).

## Runs so far

### BC v1 — job 1971111 (on Turing gpu-5-41)
- Elapsed: 7h 41min, `COMPLETED`
- Best rollout success: **6%** (3/50 at one checkpoint)
- Train loss: ~0.23–0.33 at final epochs

### DP v1 — job 1971121 (on Turing gpu-5-23)
- Elapsed: 1h 24min, `COMPLETED`
- Best rollout success: **0%** across all 4 checkpoints
- Train loss: ~0.015 (converged)

### v1 config (both methods)
| key | BC | DP |
|---|---|---|
| `experiment.rollout.n` | 50 | 50 |
| `experiment.rollout.horizon` | 400 | 400 |
| `experiment.rollout.rate` | 50 | 50 |
| `train.num_epochs` | 200 | 200 |
| `train.batch_size` | 100 | 16 |
| `train.hdf5_filter_key` | train | train |
| `train.hdf5_validation_filter_key` | valid | valid |
| `train.hdf5_cache_mode` | low_dim | low_dim |
| `train.cuda` | True | True |
| `action_config.actions.normalization` | null | min_max |
| `observation.modalities.obs.low_dim` | eef_pos, eef_quat, gripper_qpos | same |
| `observation.modalities.obs.rgb` | agentview, eye_in_hand | same |
| `rgb.core_class` | VisualCore (ResNet18, SpatialSoftmax) | same |

Slurm:
- BC: `--cpus-per-task=8 --mem=32g --gres=gpu:1 --constraint=A100|V100|A30|L40S|H100|H200`
- DP: `--cpus-per-task=8 --mem=64g --gres=gpu:1 --constraint=A100|V100|A30|L40S|H100|H200`

### BC v2 — job 1971926 (submitted 2026-04-22)
- Status: queued; fill in when finished
- Elapsed: _
- Best rollout success: _
- Train loss at final epochs: _

### DP v2 — job 1971927 (submitted 2026-04-22)
- Status: queued; fill in when finished
- Elapsed: _
- Best rollout success: _
- Train loss at final epochs: _

## Planned v2 (tuned hyperparameters)

Purpose: the PDF + TA transcript require "at least 2 sets of hyperparameters" for comparison.

### Changes from v1 → v2
| key | v1 | v2 | reason |
|---|---|---|---|
| `experiment.rollout.horizon` | 400 | **800** | avg demo length ~700; 400 cut rollouts short |
| `train.num_epochs` (BC) | 200 | 300 | more training |
| `train.num_epochs` (DP) | 200 | **500** | match BC's total samples-seen budget |
| `train.batch_size` (BC) | 100 | 100 | kept identical — only change horizon + epochs for controlled test |
| `train.batch_size` (DP) | 16 | **64** | stable gradients + match BC compute |
| `action_config.actions.normalization` (DP) | min_max | **gaussian** | min_max brittle with skewed keyboard-demo action distributions |

**Samples-seen budget (epochs × steps × batch):**
- BC v1: 200 × 100 × 100 = **2.0M**
- DP v1: 200 × 100 × 16 = **0.32M** (under-trained — only 16% of BC)
- BC v2: 300 × 100 × 100 = **3.0M**
- DP v2: 500 × 100 × 64 = **3.2M** (now matches/exceeds BC)

Everything else identical. Scripts: `cluster/06_bc_train_v2.slurm`
and `cluster/07_dp_train_v2.slurm`; original v1 scripts untouched.

## Things we decided NOT to change (and why)

| Considered | Decision | Reason |
|---|---|---|
| Recollect demos | No | v1 DP loss converged → policy learned the demos; 0% success is generalization, not data |
| Switch task to Stack/Wipe | No | PickPlaceCan has published baselines and TA-approved example |
| Switch robot | No | Panda is the standard; no benefit from swapping |
| Use low-dim observations only | No | PDF explicitly says "image-based policy" |
| Add RNN to BC | Maybe v3 | Keeps v2 one controlled-change step at a time |

## Template for future runs
When you try another variant, copy-paste and fill in:

### `<METHOD> v<N>` — job `<JOBID>` (on `<node>`)
- Elapsed: `<HH:MM>`, `<state>`
- Best rollout success: **X%**
- Train loss: ~X–Y at final epochs
- What changed vs previous: `<key=old → new>`, `<key=old → new>`
- Observations / takeaways: 1–2 lines
