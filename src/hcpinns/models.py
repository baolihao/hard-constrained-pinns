from __future__ import annotations

import math

import torch

from .config import ExperimentConfig
from .equations import initial_condition, physical_dimension


class MLP(torch.nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_layers: tuple[int, ...],
        output_dim: int,
    ) -> None:
        super().__init__()
        widths = (input_dim, *hidden_layers, output_dim)
        modules: list[torch.nn.Module] = []
        for index, (left, right) in enumerate(
            zip(widths[:-1], widths[1:], strict=True)
        ):
            modules.append(torch.nn.Linear(left, right))
            if index < len(widths) - 2:
                modules.append(torch.nn.Tanh())
        self.network = torch.nn.Sequential(*modules)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


class PaperPINN(torch.nn.Module):
    """PINN architecture and hard-IC transform specified in Section 4.1."""

    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__()
        self.config = config
        if config.method.hard_periodic:
            spatial_dimensions = 2 if config.domain.is_2d else 1
            input_dim = 2 * config.model.fourier_modes * spatial_dimensions + 2
        else:
            input_dim = 3 if config.domain.is_2d else 2
        self.mlp = MLP(
            input_dim=input_dim,
            hidden_layers=config.model.hidden_layers,
            output_dim=config.model.output_dim,
        )

    def features(
        self, t: torch.Tensor, x: torch.Tensor, y: torch.Tensor | None = None
    ) -> torch.Tensor:
        domain = self.config.domain
        tau = (t - domain.t_min) / domain.duration
        if domain.is_2d and y is None:
            raise ValueError("2D experiments require y coordinates")
        if not self.config.method.hard_periodic:
            coordinates = (tau, x, y) if y is not None else (tau, x)
            return torch.cat(coordinates, dim=1)

        modes = torch.arange(
            1,
            self.config.model.fourier_modes + 1,
            device=x.device,
            dtype=x.dtype,
        ).reshape(1, -1)
        phase = 2.0 * math.pi * (x - domain.x_min) * modes / domain.period
        features = [tau, torch.ones_like(tau), torch.cos(phase), torch.sin(phase)]
        if y is not None:
            assert domain.y_min is not None
            y_phase = 2.0 * math.pi * (y - domain.y_min) * modes / domain.y_period
            features.extend((torch.cos(y_phase), torch.sin(y_phase)))
        return torch.cat(features, dim=1)

    def forward(
        self, t: torch.Tensor, x: torch.Tensor, y: torch.Tensor | None = None
    ) -> torch.Tensor:
        raw = self.mlp(self.features(t, x, y))
        if self.config.method.hard_dirichlet:
            if self.config.equation != "allen_cahn" or raw.shape[1] != 1:
                raise ValueError("The paper's hard Dirichlet lift is defined for scalar Allen-Cahn")
            initial = initial_condition(self.config, x, y)
            decay = torch.exp(-t)
            boundary = self.config.method.dirichlet_value
            psi = initial * decay + boundary * (1.0 - decay)
            phi = t * (1.0 - x.square())
            return psi + phi * raw
        if not self.config.method.hard_initial:
            return raw

        physical_dim = physical_dimension(self.config.equation)
        if raw.shape[1] < physical_dim:
            raise ValueError("Network output is smaller than the physical solution")
        initial = initial_condition(self.config, x, y)
        decay = torch.exp(-self.config.method.decay_rate * t)
        tau = (t - self.config.domain.t_min) / self.config.domain.duration
        physical = decay * initial + tau * raw[:, :physical_dim]
        if raw.shape[1] == physical_dim:
            return physical
        return torch.cat((physical, raw[:, physical_dim:]), dim=1)


def build_model(config: ExperimentConfig, device: torch.device) -> PaperPINN:
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    return PaperPINN(config).to(device)
