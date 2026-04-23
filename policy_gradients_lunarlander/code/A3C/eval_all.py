"""Evaluate all intermediate checkpoints and report the best one."""
import argparse
import glob
import os
import subprocess
import re


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", default="models", help="Directory with checkpoints")
    parser.add_argument("--episodes", type=int, default=50, help="Episodes per checkpoint")
    parser.add_argument("--pattern", default="a3c_kuka_model_ep*.pth", help="Checkpoint glob pattern")
    args = parser.parse_args()

    # Find all intermediate checkpoints
    paths = sorted(
        glob.glob(os.path.join(args.models_dir, args.pattern)),
        key=lambda p: int(re.search(r"ep(\d+)", p).group(1))
    )

    if not paths:
        print(f"No checkpoints found matching {args.pattern} in {args.models_dir}")
        return

    print(f"Found {len(paths)} checkpoints to evaluate.\n")

    results = []
    for ckpt in paths:
        ep = int(re.search(r"ep(\d+)", ckpt).group(1))
        print(f"=== Episode {ep} ===")
        result = subprocess.run(
            ["python", "eval.py", "--checkpoint", ckpt, "--episodes", str(args.episodes), "--headless"],
            capture_output=True, text=True
        )
        # Parse "Success rate: X.XX%"
        match = re.search(r"Success rate:\s*([\d.]+)%", result.stdout)
        if match:
            rate = float(match.group(1))
            results.append((ep, rate, ckpt))
            print(f"Episode {ep}: {rate:.2f}%\n")
        else:
            print(f"Failed to parse output for {ckpt}")
            print(result.stdout[-500:])

    if results:
        results.sort(key=lambda x: x[1], reverse=True)
        print("\n" + "=" * 50)
        print("RESULTS (sorted by success rate):")
        print("=" * 50)
        for ep, rate, ckpt in results:
            print(f"  Episode {ep}: {rate:.2f}%")
        print("\nBEST CHECKPOINT:")
        ep, rate, ckpt = results[0]
        print(f"  {ckpt}")
        print(f"  Episode {ep}: {rate:.2f}% success rate")


if __name__ == "__main__":
    main()
