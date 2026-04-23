import torch
import numpy as np
from typing import Dict, Any


class PushPhysics:
    """Physics engine for push interactions"""

    def __init__(
        self, mass: float = 0.1, size: float = 0.1, inertia_factor: float = 1 / 12
    ):
        # Object properties
        self.mass = float(mass)
        self.size = float(size)
        self.inertia_factor = float(inertia_factor)
        self.inertia = self.inertia_factor * self.mass * (self.size**2)

        # Default simulation parameters
        self._push_duration = 3.0
        self._simulation_steps = 100

    @classmethod
    def from_config(cls, physics_config: Dict[str, Any]) -> "PushPhysics":
        """Create PushPhysics instance from config dictionary"""
        # TODO: Extract object properties from config
        instance = cls(
            mass=physics_config.get("mass", 0.1),
            size=physics_config.get("size", 0.1),
            inertia_factor=physics_config.get("inertia_factor", 1 / 12),
        )
        # TODO: Set simulation parameters
        instance._push_duration = physics_config.get("push_duration", 3.0)
        instance._simulation_steps = physics_config.get("simulation_steps", 100)

        return instance

    def compute_motion(
        self, push_params: torch.Tensor, duration: float = None, steps: int = None
    ) -> torch.Tensor:
        """
        Compute object motion given push parameters

        Args:
            push_params: [batch_size, 3] tensor of [rotation, side, distance]
            duration: Duration of push in seconds (optional)
            steps: Number of simulation steps (optional)

        Returns:
            [batch_size, 3] tensor of [x, y, theta] final states
        """
        if push_params.ndim != 2 or push_params.shape[1] != 3:
            raise ValueError(f"Expected push_params shape (B, 3), got {push_params.shape}")

        # TODO: Define motion duration and steps
        T = duration if duration is not None else self._push_duration
        num_steps = steps if steps is not None else self._simulation_steps
        if T <= 0:
            raise ValueError("Push duration T must be positive.")
        if num_steps <= 0:
            raise ValueError("Number of simulation steps must be positive.")
        dt = T / num_steps

        # TODO: Extract push parameters (rotation, side, distance)
        theta0 = push_params[:, 0]   # theta_push — only used for frame rotation
        d = push_params[:, 1]        # contact point distance
        D = push_params[:, 2]        # total push distance
        batch_size = push_params.shape[0]

        # TODO: Compute velocity profile
        # appendix: v_max = 2D / T
        v_max = 2.0 * D / T

        # TODO: Initialize states (x, y, theta)
        theta = torch.zeros(batch_size, dtype=push_params.dtype, device=push_params.device)
        x = torch.zeros(batch_size, dtype=push_params.dtype, device=push_params.device)
        y = torch.zeros(batch_size, dtype=push_params.dtype, device=push_params.device)

        # TODO: Loop through simulation steps to update states
        # appendix section 6: numerical integration
        for i in range(num_steps):
            t_i = i * dt
            phase = 2.0 * np.pi * t_i / T - np.pi / 2.0
            v_i = v_max * (0.5 * np.sin(phase) + 0.5)

            tau_i = self.mass * v_i * d
            alpha_i = tau_i / self.inertia
            delta_theta = 0.5 * alpha_i * (dt ** 2)
            theta = theta + delta_theta

            x = x + (-v_i * torch.cos(theta) * dt)
            y = y + (-v_i * torch.sin(theta) * dt)

        # TODO: Transform local frame motion to global frame
        # appendix section 5: rotation matrix with theta0
        x_global = torch.cos(theta0) * x - torch.sin(theta0) * y
        y_global = torch.sin(theta0) * x + torch.cos(theta0) * y

        return torch.stack([x_global, y_global, theta], dim=1)


def predict_physics(push_params, T, mass, size, num_steps=100):
    if push_params.shape != (3,):
        raise ValueError(f"push_params should be (3,), got {push_params.shape}")
    if T <= 0:
        raise ValueError("T must be positive")
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")

    I = (1.0 / 12.0) * mass * (size ** 2)
    dt = T / num_steps

    theta0 = push_params[0]
    d      = push_params[1]
    D      = push_params[2]
    v_max  = 2.0 * D / T

    theta = 0.0
    x     = 0.0
    y     = 0.0

    for i in range(num_steps):
        t_i = i * dt
        phase = 2.0 * np.pi * t_i / T - np.pi / 2.0
        v_i = v_max * (0.5 * np.sin(phase) + 0.5)

        tau_i = mass * v_i * d
        alpha_i = tau_i / I
        theta += 0.5 * alpha_i * dt**2

        x += -v_i * np.cos(theta) * dt
        y += -v_i * np.sin(theta) * dt

    x_global = np.cos(theta0) * x - np.sin(theta0) * y
    y_global = np.sin(theta0) * x + np.cos(theta0) * y

    return np.array([x_global, y_global, theta])


def predict_physics_batch(X, cfg):
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError(f"Expected X shape (N,3), got {X.shape}")

    phys      = cfg.model["physics"]
    mass      = phys["mass"]
    size      = phys["size"]
    T         = phys["push_duration"]
    num_steps = phys["simulation_steps"]

    out = np.zeros((X.shape[0], 3), dtype=X.dtype)
    for i in range(X.shape[0]):
        out[i] = predict_physics(X[i], T, mass, size, num_steps)
    return out
