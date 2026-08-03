from __future__ import annotations

import math

import torch

from .config import ExperimentConfig
from .constraints import ConstraintTransform, validate_constraint_compatibility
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
    """Paper PINN with composable initial, periodic, and boundary transforms."""

    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__()
        self.config = config
        constraints = config.resolved_constraints
        axes = {"x": constraints.x, "y": constraints.y}
        self.hard_periodic_axes = {
            name
            for name, axis in axes.items()
            if axis is not None
            and axis.type == "periodic"
            and axis.enforcement == "hard"
        }
        spatial_axes = ("x", "y") if config.domain.is_2d else ("x",)
        if self.hard_periodic_axes:
            input_dim = 2 + sum(
                2 * config.model.fourier_modes
                if axis_name in self.hard_periodic_axes
                else 1
                for axis_name in spatial_axes
            )
        else:
            input_dim = 3 if config.domain.is_2d else 2
        self.mlp = MLP(
            input_dim=input_dim,
            hidden_layers=config.model.hidden_layers,
            output_dim=config.model.output_dim,
        )
        validate_constraint_compatibility(config)
        self.constraint_transform = ConstraintTransform(config)

    def features(
        self, t: torch.Tensor, x: torch.Tensor, y: torch.Tensor | None = None
    ) -> torch.Tensor:
        domain = self.config.domain
        tau = (t - domain.t_min) / domain.duration
        if domain.is_2d and y is None:
            raise ValueError("2D experiments require y coordinates")
        if not self.hard_periodic_axes:
            coordinates = (tau, x, y) if y is not None else (tau, x)
            return torch.cat(coordinates, dim=1)

        modes = torch.arange(
            1,
            self.config.model.fourier_modes + 1,
            device=x.device,
            dtype=x.dtype,
        ).reshape(1, -1)
        features = [tau, torch.ones_like(tau)]
        if "x" in self.hard_periodic_axes:
            phase = 2.0 * math.pi * (x - domain.x_min) * modes / domain.period
            features.extend((torch.cos(phase), torch.sin(phase)))
        else:
            features.append(x)
        if y is not None:
            if "y" in self.hard_periodic_axes:
                assert domain.y_min is not None
                y_phase = 2.0 * math.pi * (y - domain.y_min) * modes / domain.y_period
                features.extend((torch.cos(y_phase), torch.sin(y_phase)))
            else:
                features.append(y)
        return torch.cat(features, dim=1)

    def _apply_initial(
        self,
        raw: torch.Tensor,
        t: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor | None,
    ) -> torch.Tensor:
        physical_dim = physical_dimension(self.config.equation)
        if raw.shape[1] < physical_dim:
            raise ValueError("Network output is smaller than the physical solution")
        physical_raw = raw[:, :physical_dim]
        if self.config.resolved_constraints.initial.enforcement != "hard":
            physical = physical_raw
        else:
            initial = initial_condition(self.config, x, y)
            elapsed = t - self.config.domain.t_min
            decay = torch.exp(-self.config.method.decay_rate * elapsed)
            tau = elapsed / self.config.domain.duration
            physical = decay * initial + tau * physical_raw
        if raw.shape[1] == physical_dim:
            return physical
        return torch.cat((physical, raw[:, physical_dim:]), dim=1)

    def _base_solution(
        self, t: torch.Tensor, x: torch.Tensor, y: torch.Tensor | None = None
    ) -> torch.Tensor:
        raw = self.mlp(self.features(t, x, y))
        return self._apply_initial(raw, t, x, y)

    def _y_constrained_base(
        self,
        t: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor | None,
    ) -> torch.Tensor:
        if y is None:
            raise ValueError("A y-axis constraint requires y coordinates")
        base = self._base_solution(t, x, y)
        return self.constraint_transform.apply_axis(
            "y",
            base,
            self._base_solution,
            t,
            x,
            y,
        )

    def forward(
        self, t: torch.Tensor, x: torch.Tensor, y: torch.Tensor | None = None
    ) -> torch.Tensor:
        raw = self.mlp(self.features(t, x, y))
        base = self._apply_initial(raw, t, x, y)
        if self.constraint_transform.legacy_dirichlet_pair:
            initial = initial_condition(self.config, x)
            return self.constraint_transform.apply_legacy_dirichlet(
                raw,
                t,
                x,
                initial,
            )

        constraints = self.config.resolved_constraints
        constrained = base
        source_function = self._base_solution
        if constraints.y is not None and constraints.y.type == "separated":
            if y is None:
                raise ValueError("A y-axis constraint requires y coordinates")
            constrained = self.constraint_transform.apply_axis(
                "y",
                constrained,
                self._base_solution,
                t,
                x,
                y,
            )
            source_function = self._y_constrained_base
        if constraints.x.type == "separated":
            constrained = self.constraint_transform.apply_axis(
                "x",
                constrained,
                source_function,
                t,
                x,
                y,
            )
        if self.config.geometry is not None:
            if y is None:
                raise ValueError("Implicit geometry requires y coordinates")
            initial = initial_condition(self.config, x, y)
            constrained = self.constraint_transform.apply_surface(
                raw,
                constrained,
                t,
                x,
                y,
                initial,
            )
        return constrained


def build_model(config: ExperimentConfig, device: torch.device) -> PaperPINN:
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    return PaperPINN(config).to(device)
