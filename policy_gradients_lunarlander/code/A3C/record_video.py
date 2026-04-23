import argparse
import numpy as np
import torch
import pybullet as p
import imageio

from helpers.config import load_config
from helpers.utils import get_network_input_shape, get_screen, make_env, setup_camera
from lib.a3c.model import ActorCritic


def record_episodes(checkpoint_path, num_videos=3, output_dir="videos"):
    import os
    os.makedirs(output_dir, exist_ok=True)

    config = load_config(headless=True)
    config["device"] = "cpu"
    config["env"]["maxSteps"] = 100  # longer episodes for better videos
    device = torch.device("cpu")

    env = make_env(config, worker_id=0)
    env.reset()
    setup_camera(env, config)

    action_dim = env.action_space.shape[0]

    model = ActorCritic(
        state_size=config["network"]["state_size"],
        action_size=action_dim,
        shared_layers=config["network"]["shared_layers"],
        critic_hidden_layers=config["network"]["critic_hidden_layers"],
        actor_hidden_layers=config["network"]["actor_hidden_layers"],
        init_type=config["network"]["init_type"],
        seed=0,
    ).to(device)

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    for vid_idx in range(num_videos):
        env.reset()
        setup_camera(env, config)
        state = get_screen(env, device, config)

        frames = []
        done = False
        ep_reward = 0.0

        while not done:
            # Capture frame from PyBullet camera
            width, height = 320, 320
            view_matrix = env._view_matrix
            proj_matrix = env._proj_matrix
            _, _, rgb, _, _ = p.getCameraImage(
                width, height, view_matrix, proj_matrix,
                renderer=p.ER_TINY_RENDERER
            )
            frame = np.array(rgb, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
            frames.append(frame)

            with torch.no_grad():
                action_loc, _ = model(state)
                action = torch.tanh(action_loc)
            action_np = action.squeeze(0).cpu().numpy()

            _, reward, done, _ = env.step(action_np)
            state = get_screen(env, device, config)
            ep_reward += float(reward)

        # After episode ends, capture extra frames showing the lift/result
        for _ in range(60):
            p.stepSimulation()
            frames.append(capture_frame(env))

        success = "success" if ep_reward >= 0.5 else "fail"
        video_path = os.path.join(output_dir, f"a3c_kuka_{vid_idx+1}_{success}.mp4")
        # Slow down: duplicate each frame 30x and play at 10fps -> each step lasts 3s
        slow_frames = [f for f in frames for _ in range(30)]
        imageio.mimsave(video_path, slow_frames, fps=10, macro_block_size=1)
        print(f"Video {vid_idx+1} saved: {video_path} | Reward: {ep_reward:.2f} ({success})")

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-videos", type=int, default=3)
    parser.add_argument("--output-dir", default="videos")
    args = parser.parse_args()

    record_episodes(args.checkpoint, args.num_videos, args.output_dir)
