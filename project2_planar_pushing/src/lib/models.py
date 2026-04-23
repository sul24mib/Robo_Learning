import torch
import torch.nn as nn
from typing import Dict, Any, List
import numpy as np
from tqdm import tqdm

from .physics import PushPhysics


class NNModel(nn.Module):
    """Base neural network architecture"""

    def __init__(self, input_dim: int, output_dim: int, hidden_dims: List[int]):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(prev_dim, hidden_dim), nn.ReLU()])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.layers = nn.Sequential(*layers)

    # TODO: Implement forward function
    def forward(self, x):
        return self.layers(x)

    # TODO: Implement loss function
    def loss(self, pred, target):
        return nn.functional.mse_loss(pred, target)

    # TODO: Implement accuracy function
    def accuracy(self, pred, target):
        mse = nn.functional.mse_loss(pred, target, reduction='none').mean(dim=1)
        return (mse < 0.01).float().mean()


BaseNet = NNModel


class NNPhysicsModel(BaseNet):
    """Neural network with physics knowledge"""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: List[int],
        physics: PushPhysics,
    ):
        super().__init__(input_dim + output_dim, output_dim, hidden_dims)
        self.physics = physics
        self.requires_grad = True

    # TODO: Implement forward function
    def forward(self, x):
        physics_pred = self.physics.compute_motion(x)
        combined = torch.cat([x, physics_pred], dim=1)
        return self.layers(combined)


class PushPlanner:
    """High-level push planning and training"""

    def __init__(
        self, model_config: Dict[str, Any], physics_sampling_config: Dict[str, Any]
    ):
        self.model_config = model_config
        self.physics_sampling_config = physics_sampling_config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # TODO: Initialize models
        self.forward_model = PushNetFactory.create(model_config)

        # TODO: Move models to device
        if isinstance(self.forward_model, nn.Module):
            self.forward_model.to(self.device)

        # TODO: Setup optimizers
        if isinstance(self.forward_model, nn.Module):
            lr = model_config["optimizer"]["learning_rate"]
            self.forward_optimizer = torch.optim.Adam(
                self.forward_model.parameters(), lr=lr
            )
        else:
            self.forward_optimizer = None

    # TODO: Implement optimize_push function
    def optimize_push(self, target_state):
        max_iter = self.physics_sampling_config.get("max_iterations", 2000)
        lr = self.physics_sampling_config.get("learning_rate", 0.001)
        s_range = self.physics_sampling_config["side_range"]
        d_range = self.physics_sampling_config["distance_range"]

        params = torch.zeros(1, 3, device=self.device, requires_grad=True)
        opt = torch.optim.Adam([params], lr=lr)
        tgt = torch.tensor(target_state, dtype=torch.float32, device=self.device).unsqueeze(0)

        for _ in range(max_iter):
            pred = self.forward_model(params)
            loss = nn.functional.mse_loss(pred, tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                params[:, 1].clamp_(s_range[0], s_range[1])
                params[:, 2].clamp_(d_range[0], d_range[1])

        return params.detach()

    # TODO: Implement plan_push function
    def plan_push(self, target_state):
        num_samples = self.physics_sampling_config.get("num_samples", 50)
        best_loss = float('inf')
        best_params = None
        tgt = torch.tensor(target_state, dtype=torch.float32, device=self.device).unsqueeze(0)

        for _ in range(num_samples):
            params = self.optimize_push(target_state)
            with torch.no_grad():
                pred = self.forward_model(params)
                cur_loss = nn.functional.mse_loss(pred, tgt).item()
            if cur_loss < best_loss:
                best_loss = cur_loss
                best_params = params

        return best_params, best_loss

    # TODO: Implement train_epoch function
    def train_epoch(self, dataloader):
        if not isinstance(self.forward_model, nn.Module):
            raise TypeError("train_epoch only works with neural network models")
        self.forward_model.train()
        running_loss = 0.0
        n = 0
        for xb, yb in dataloader:
            xb, yb = xb.to(self.device), yb.to(self.device)
            pred = self.forward_model(xb)
            loss = self.forward_model.loss(pred, yb)
            self.forward_optimizer.zero_grad()
            loss.backward()
            self.forward_optimizer.step()
            running_loss += loss.item() * xb.size(0)
            n += xb.size(0)
        return running_loss / n


class PushNetFactory:
    """Factory for creating different types of push networks"""

    @staticmethod
    def create(config: Dict[str, Any]) -> nn.Module:
        network_config = config["network"]
        physics_config = config["physics"]
        model_type = network_config["type"]
        hidden_dims = network_config["hidden_dims"]

        if model_type == "NNModel":
            return NNModel(
                network_config["input_dim"], network_config["task_dim"], hidden_dims
            )
        elif model_type == "PhysicsModel":
            return PushPhysics.from_config(physics_config)
        else:
            physics = PushPhysics.from_config(physics_config)
            return NNPhysicsModel(
                network_config["input_dim"],
                network_config["task_dim"],
                hidden_dims,
                physics,
            )

    # TODO: Expand factory as needed
