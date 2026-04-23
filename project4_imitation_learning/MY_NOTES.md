# Personal Notes — Teleop Resume Guide

Not part of the assignment submission. Exclude this file from the final zip.

## Resume teleop collection

Open a new Terminal (or VS Code terminal) and run:

```bash
conda activate robomimic_env
unset MUJOCO_GL
cd /Users/sulkiami/Desktop/Robotics_ML/Project4

python robosuite/robosuite/scripts/collect_human_demonstrations.py \
    --environment PickPlaceCan \
    --robots Panda \
    --device keyboard \
    --directory /Users/sulkiami/Desktop/Robotics_ML/Project4/demos
```

A MuJoCo window opens — click it to give it keyboard focus.

## Keyboard controls

| Keys       | Action                          |
|------------|---------------------------------|
| w a s d    | move arm horizontally (x/y)     |
| r f        | move arm vertically (up/down)   |
| z x        | rotate about x-axis             |
| t g        | rotate about y-axis             |
| c v        | rotate about z-axis             |
| spacebar   | toggle gripper (open/close)     |
| q          | end current demo (saves if success) |
| ESC        | quit the session                |

## macOS permission note

pynput needs Input Monitoring permission for whichever app launches Python
(e.g. VS Code or Terminal). If keys stop registering after a macOS update,
re-grant in: System Settings → Privacy & Security → Input Monitoring.

## Check collected demos

```bash
find /Users/sulkiami/Desktop/Robotics_ML/Project4/demos
```

Look for a timestamped folder containing `demo.hdf5`. Target: 50+ successful demos.

## Next steps after 50 demos (for reference)

1. Convert to robomimic format:
   ```bash
   cd /Users/sulkiami/Desktop/Robotics_ML/Project4/robomimic/robomimic/scripts
   python conversion/convert_robosuite.py --dataset <PATH_TO_demo.hdf5>
   ```

2. Train/val split:
   ```bash
   python split_train_val.py --dataset <PATH_TO_demo.hdf5> --ratio 0.1
   ```

3. Render image observations:
   ```bash
   python dataset_states_to_obs.py \
       --dataset <PATH_TO_demo.hdf5> \
       --output_name image_demo.hdf5 \
       --done_mode 2 \
       --camera_names agentview robot0_eye_in_hand \
       --camera_height 84 --camera_width 84 \
       --compress
   ```

## Env settings that matter

- Python 3.8 via conda env `robomimic_env`
- `MUJOCO_GL` must be **unset** on macOS (`egl` is Linux-only)
- pynput pinned: `pynput==1.7.6`, `pyobjc-*==9.2` (newer pyobjc needs Python 3.9+)
