import argparse
import torch
from lib.models import PushPlanner
from helpers.utils import (
    load_data,
    prepare_dataloader,
    evaluate_planner,
    save_checkpoint,
    load_checkpoint,
)
from helpers.config import load_config
from tqdm import tqdm
from colorama import init, Fore, Style

# Initialize colorama
init()


def print_header(text: str):
    print(f"\n{Fore.CYAN}{Style.BRIGHT}{text}{Style.RESET_ALL}")


def print_success(text: str):
    print(f"{Fore.GREEN}{text}{Style.RESET_ALL}")


def print_info(text: str):
    print(f"{Fore.YELLOW}{text}{Style.RESET_ALL}")


def print_error(text: str):
    print(f"{Fore.RED}{text}{Style.RESET_ALL}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train push planning model")
    parser.add_argument("--config", type=str, default=None, help="Path to config file")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint file to resume training",
    )
    return parser.parse_args()


def main():
    # Parse command line arguments
    args = parse_args()

    # Load configuration
    config = load_config(args.config)
    device = config.get_device()
    print_info(f"Using device: {device}")

    # Load data
    print_header("Loading Data")
    x_data, y_data = load_data(config)
    print_info(f"Loaded data shapes: x={x_data.shape}, y={y_data.shape}")

    # ToDO: Call Dataloader
    dataloader = prepare_dataloader(x_data, y_data, config)

    # ToDO: Call Physics Push Planner
    planner = PushPlanner(config.model, config.physics_sampling)
    is_trainable = isinstance(planner.forward_model, torch.nn.Module)

    if args.checkpoint and is_trainable:
        start_epoch, _, _ = load_checkpoint(planner, args.checkpoint)
        print_info(f"Resumed from checkpoint epoch {start_epoch}")

    print_header("Starting Training")
    pbar = tqdm(range(config.training["num_epochs"]), desc="Training Progress")

    # ToDO: Implement training loop
    for epoch in pbar:
        if is_trainable:
            epoch_loss = planner.train_epoch(dataloader)
            pbar.set_postfix(loss=f"{epoch_loss:.6f}")

            if (epoch + 1) % config.training["eval_frequency"] == 0:
                eval_loss = evaluate_planner(planner, dataloader, device)
                print_info(f"Epoch {epoch+1}: train_loss={epoch_loss:.6f}, eval_loss={eval_loss:.6f}")

            if (epoch + 1) % config.training["checkpoint_frequency"] == 0:
                save_checkpoint(planner, epoch + 1, epoch_loss, 0.0, config)
        else:
            print_info("PhysicsModel is not trainable, skipping training.")
            break

    print_success("\nTraining completed!")

    # Test prediction
    print_header("Testing Prediction")

    # ToDo: Test the Model
    if is_trainable:
        eval_loss = evaluate_planner(planner, dataloader, device)
        print_info(f"Final evaluation loss: {eval_loss:.6f}")

    # ToDO: Make Some predictions with model
    # Make predictions with the model
    with torch.no_grad():
        # Move tensors to appropriate device
        x_tensor = torch.FloatTensor(x_data).to(device)
        y_tensor = torch.FloatTensor(y_data).to(device)
        # Do forward and calculate error
        if is_trainable:
            y_pred = planner.forward_model(x_tensor)
        else:
            y_pred = planner.forward_model.compute_motion(x_tensor)
        mse = torch.mean((y_pred - y_tensor) ** 2).item()
        print_info(f"Full dataset MSE: {mse:.6f}")
        for i in range(5):
            print(f"  pred: {y_pred[i].cpu().numpy()}, true: {y_data[i]}")


if __name__ == "__main__":
    main()
