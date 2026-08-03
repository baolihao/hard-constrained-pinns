from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .config import ExperimentConfig
from .constraints import (
    apply_axis_operator,
    apply_surface_operator,
    boundary_components,
    boundary_target,
)
from .data import ReferenceSolution, relative_errors
from .equations import initial_condition, physical_dimension, residual_dimension, residuals
from .geometry import points_inside_geometry
from .models import PaperPINN, build_model
from .sampling import sample_training_points


@dataclass(frozen=True)
class RuntimeOptions:
    adam_steps: int | None = None
    lbfgs_steps: int | None = None
    interior_points: int | None = None
    log_every: int = 1000


@dataclass
class TrainingResult:
    model: PaperPINN
    adaptive_weights: torch.Tensor
    rba_weights: torch.Tensor
    history: list[dict[str, float | str]]
    elapsed_seconds: float


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _tensor(
    array: np.ndarray,
    device: torch.device,
    *,
    requires_grad: bool = False,
) -> torch.Tensor:
    return torch.tensor(
        array,
        dtype=torch.float32,
        device=device,
        requires_grad=requires_grad,
    )


def _coordinates(
    points: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    t = _tensor(points[:, 0:1], device, requires_grad=True)
    x = _tensor(points[:, 1:2], device, requires_grad=True)
    y = None
    if points.shape[1] == 3:
        y = _tensor(points[:, 2:3], device, requires_grad=True)
    return t, x, y


def _derivative(value: torch.Tensor, variable: torch.Tensor) -> torch.Tensor:
    result = torch.autograd.grad(
        value,
        variable,
        grad_outputs=torch.ones_like(value),
        create_graph=True,
        retain_graph=True,
    )[0]
    if result is None:
        raise RuntimeError("Autograd returned no derivative")
    return result


class Trainer:
    def __init__(
        self,
        config: ExperimentConfig,
        device: torch.device,
        options: RuntimeOptions | None = None,
    ) -> None:
        self.config = config
        self.device = device
        self.options = options or RuntimeOptions()
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        self.model = build_model(config, device)
        self.points = sample_training_points(
            config,
            interior_count=self.options.interior_points,
        )
        self.adaptive_weights = torch.nn.Parameter(
            torch.ones(
                (len(self.points.interior), residual_dimension(config.equation)),
                device=device,
            )
        )
        self.rba_weights = torch.ones_like(self.adaptive_weights, requires_grad=False)
        self.history: list[dict[str, float | str]] = []
        self.rng = np.random.default_rng(config.seed)
        self._batch_order = np.arange(len(self.points.interior))
        self.rng.shuffle(self._batch_order)
        self._batch_cursor = 0

    def load_checkpoint(self, path: str | Path, *, strict_weights: bool = True) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        stored_weights = checkpoint.get("adaptive_weights")
        if stored_weights is not None:
            if tuple(stored_weights.shape) != tuple(self.adaptive_weights.shape):
                if strict_weights:
                    raise ValueError("Checkpoint adaptive-weight shape does not match this run")
            else:
                with torch.no_grad():
                    self.adaptive_weights.copy_(stored_weights.to(self.device))
        stored_rba = checkpoint.get("rba_weights")
        if stored_rba is not None:
            if tuple(stored_rba.shape) != tuple(self.rba_weights.shape):
                if strict_weights:
                    raise ValueError("Checkpoint RBA-weight shape does not match this run")
            else:
                self.rba_weights.copy_(stored_rba.to(self.device))

    def _periodic_axis_loss(self, axis_name: str) -> torch.Tensor:
        if axis_name == "x":
            lower_points = self.points.boundary_left
            upper_points = self.points.boundary_right
        else:
            if self.points.boundary_bottom is None or self.points.boundary_top is None:
                raise ValueError("A y-periodic loss requires 2D boundary points")
            lower_points = self.points.boundary_bottom
            upper_points = self.points.boundary_top
        t_lower, x_lower, y_lower = _coordinates(lower_points, self.device)
        t_upper, x_upper, y_upper = _coordinates(upper_points, self.device)
        lower = self.model(t_lower, x_lower, y_lower)
        upper = self.model(t_upper, x_upper, y_upper)
        result = torch.mean((lower - upper).square())
        lower_coordinate = x_lower if axis_name == "x" else y_lower
        upper_coordinate = x_upper if axis_name == "x" else y_upper
        assert lower_coordinate is not None and upper_coordinate is not None
        for component in range(self.config.model.output_dim):
            lower_derivative = _derivative(
                lower[:, component : component + 1], lower_coordinate
            )
            upper_derivative = _derivative(
                upper[:, component : component + 1], upper_coordinate
            )
            result = result + torch.mean(
                (lower_derivative - upper_derivative).square()
            )
        return result

    def _separated_axis_loss(self, axis_name: str) -> torch.Tensor:
        constraints = self.config.resolved_constraints
        axis = constraints.x if axis_name == "x" else constraints.y
        if axis is None:
            return torch.zeros((), device=self.device)
        if axis_name == "x":
            boundary_points = {
                "lower": self.points.boundary_left,
                "upper": self.points.boundary_right,
            }
        else:
            if self.points.boundary_bottom is None or self.points.boundary_top is None:
                raise ValueError("A separated y loss requires 2D boundary points")
            boundary_points = {
                "lower": self.points.boundary_bottom,
                "upper": self.points.boundary_top,
            }
        result = torch.zeros((), device=self.device)
        for side, conditions in (("lower", axis.lower), ("upper", axis.upper)):
            t_boundary, x_boundary, y_boundary = _coordinates(
                boundary_points[side], self.device
            )
            values = self.model(t_boundary, x_boundary, y_boundary)
            coordinate = x_boundary if axis_name == "x" else y_boundary
            assert coordinate is not None
            for boundary in conditions:
                if boundary.enforcement == "hard":
                    continue
                components = boundary_components(
                    boundary,
                    self.config.model.output_dim,
                )
                actual = apply_axis_operator(
                    self.config,
                    values[:, list(components)],
                    coordinate,
                    boundary,
                    side,
                    t_boundary,
                    x_boundary,
                    y_boundary,
                )
                target = boundary_target(
                    self.config,
                    boundary,
                    t_boundary,
                    x_boundary,
                    y_boundary,
                )
                result = result + torch.mean((actual - target).square())
        return result

    def _soft_constraint_loss(self) -> torch.Tensor:
        config = self.config
        result = torch.zeros((), device=self.device)
        physical_dim = physical_dimension(config.equation)

        constraints = config.resolved_constraints
        if constraints.initial.enforcement == "soft":
            t_initial, x_initial, y_initial = _coordinates(
                self.points.initial, self.device
            )
            prediction = self.model(t_initial, x_initial, y_initial)[:, :physical_dim]
            target = initial_condition(config, x_initial, y_initial)
            result = result + torch.mean((prediction - target).square())

        axes = [("x", constraints.x)]
        if constraints.y is not None:
            axes.append(("y", constraints.y))
        for axis_name, axis in axes:
            if axis.type == "periodic" and axis.enforcement == "soft":
                result = result + self._periodic_axis_loss(axis_name)
            elif axis.type == "separated":
                result = result + self._separated_axis_loss(axis_name)
        if constraints.surface:
            if self.points.boundary_geometry is None:
                raise ValueError("Surface constraints require implicit-geometry points")
            t_surface, x_surface, y_surface = _coordinates(
                self.points.boundary_geometry,
                self.device,
            )
            assert y_surface is not None
            values = self.model(t_surface, x_surface, y_surface)
            for boundary in constraints.surface:
                if boundary.enforcement == "hard":
                    continue
                components = boundary_components(
                    boundary,
                    self.config.model.output_dim,
                )
                actual = apply_surface_operator(
                    self.config,
                    values[:, list(components)],
                    x_surface,
                    y_surface,
                    boundary,
                    t_surface,
                )
                target = boundary_target(
                    self.config,
                    boundary,
                    t_surface,
                    x_surface,
                    y_surface,
                )
                result = result + torch.mean((actual - target).square())
        return result

    def _residual_loss(
        self, indices: np.ndarray | None = None, *, update_rba: bool = False
    ) -> torch.Tensor:
        selected = self.points.interior if indices is None else self.points.interior[indices]
        t, x, y = _coordinates(selected, self.device)
        equation_residuals = residuals(self.config, self.model, t, x, y)
        baseline = self.config.method.baseline
        if baseline == "causal":
            order = torch.argsort(t[:, 0])
            time_losses = torch.stack(
                [chunk.square().mean() for chunk in torch.chunk(
                    equation_residuals[order],
                    min(self.config.method.causal_chunks, len(order)),
                )]
            )
            preceding = torch.cumsum(time_losses.detach(), dim=0) - time_losses.detach()
            weights = torch.exp(-self.config.method.causal_epsilon * preceding)
            return torch.mean(weights * time_losses)
        if baseline == "rba":
            attention = self.rba_weights if indices is None else self.rba_weights[indices]
            if update_rba:
                with torch.no_grad():
                    magnitude = equation_residuals.detach().abs()
                    normalized = magnitude / magnitude.max().clamp_min(1e-12)
                    updated = (
                        self.config.method.rba_decay * attention
                        + self.config.method.rba_eta * normalized
                    )
                    if indices is None:
                        self.rba_weights.copy_(updated)
                    else:
                        self.rba_weights[indices] = updated
                    attention = updated
            equation_residuals = attention * equation_residuals
        if self.config.method.self_adaptive:
            weights = self.adaptive_weights if indices is None else self.adaptive_weights[indices]
            equation_residuals = weights * equation_residuals
        return torch.mean(equation_residuals.square())

    def _batch_indices(self) -> np.ndarray | None:
        if not self.config.method.mini_batch:
            return None
        count = len(self.points.interior)
        size = min(self.config.method.batch_size, count)
        if self._batch_cursor >= count:
            self.rng.shuffle(self._batch_order)
            self._batch_cursor = 0
        stop = min(self._batch_cursor + size, count)
        indices = self._batch_order[self._batch_cursor:stop]
        self._batch_cursor = stop
        return indices

    def train(self) -> TrainingResult:
        config = self.config
        adam_steps = (
            config.optimizer.adam_steps
            if self.options.adam_steps is None
            else self.options.adam_steps
        )
        lbfgs_steps = (
            config.optimizer.lbfgs_steps
            if self.options.lbfgs_steps is None
            else self.options.lbfgs_steps
        )
        model_optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.optimizer.adam_lr
        )
        weight_optimizer = None
        if config.method.self_adaptive:
            weight_optimizer = torch.optim.Adam(
                [self.adaptive_weights], lr=config.optimizer.adaptive_lr
            )

        started = time.perf_counter()
        self.model.train()
        for step in range(1, adam_steps + 1):
            model_optimizer.zero_grad(set_to_none=True)
            if weight_optimizer:
                weight_optimizer.zero_grad(set_to_none=True)
            loss = self._residual_loss(
                self._batch_indices(), update_rba=config.method.baseline == "rba"
            ) + self._soft_constraint_loss()
            loss.backward()
            model_optimizer.step()
            if weight_optimizer:
                if self.adaptive_weights.grad is None:
                    raise RuntimeError("Missing self-adaptive weight gradient")
                self.adaptive_weights.grad.neg_()
                weight_optimizer.step()

            if step == 1 or step % self.options.log_every == 0 or step == adam_steps:
                record = {"stage": "adam", "step": float(step), "loss": float(loss.item())}
                self.history.append(record)
                print(f"Adam {step:6d}/{adam_steps}: loss={loss.item():.6e}")

        if lbfgs_steps > 0:
            self.adaptive_weights.requires_grad_(False)
            optimizer = torch.optim.LBFGS(
                self.model.parameters(),
                lr=config.optimizer.lbfgs_lr,
                max_iter=lbfgs_steps,
                max_eval=lbfgs_steps,
                history_size=50,
                tolerance_grad=1e-7,
                tolerance_change=np.finfo(float).eps,
                line_search_fn="strong_wolfe",
            )
            calls = 0

            def closure() -> torch.Tensor:
                nonlocal calls
                optimizer.zero_grad(set_to_none=True)
                lbfgs_loss = self._residual_loss() + self._soft_constraint_loss()
                lbfgs_loss.backward()
                calls += 1
                if calls == 1 or calls % self.options.log_every == 0:
                    self.history.append(
                        {
                            "stage": "lbfgs",
                            "step": float(calls),
                            "loss": float(lbfgs_loss.item()),
                        }
                    )
                    print(f"L-BFGS eval {calls:6d}: loss={lbfgs_loss.item():.6e}")
                return lbfgs_loss

            optimizer.step(closure)

        elapsed = time.perf_counter() - started
        return TrainingResult(
            self.model,
            self.adaptive_weights.detach().cpu(),
            self.rba_weights.detach().cpu(),
            self.history,
            elapsed,
        )


def predict_reference_grid(
    config: ExperimentConfig,
    model: PaperPINN,
    reference: ReferenceSolution,
    device: torch.device,
) -> np.ndarray:
    time_grid, space_grid = np.meshgrid(reference.t, reference.x)
    points = np.column_stack((time_grid.ravel(), space_grid.ravel()))
    t = _tensor(points[:, 0:1], device)
    x = _tensor(points[:, 1:2], device)
    model.eval()
    with torch.no_grad():
        prediction = model(t, x)[:, : physical_dimension(config.equation)]
    return prediction.cpu().numpy().reshape(
        len(reference.x), len(reference.t), physical_dimension(config.equation)
    )


def predict_2d_grid(
    config: ExperimentConfig,
    model: PaperPINN,
    device: torch.device,
    *,
    times: np.ndarray,
    grid_size: int = 201,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not config.domain.is_2d:
        raise ValueError("predict_2d_grid requires a 2D experiment")
    assert config.domain.y_min is not None and config.domain.y_max is not None
    x_values = np.linspace(config.domain.x_min, config.domain.x_max, grid_size)
    y_values = np.linspace(config.domain.y_min, config.domain.y_max, grid_size)
    x_grid, y_grid = np.meshgrid(x_values, y_values, indexing="ij")
    geometry_mask = None
    if config.geometry is not None:
        geometry_mask = points_inside_geometry(
            config,
            np.column_stack((x_grid.ravel(), y_grid.ravel())),
        ).reshape(grid_size, grid_size)
    predictions: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for time_value in times:
            t = _tensor(np.full((x_grid.size, 1), time_value), device)
            x = _tensor(x_grid.reshape(-1, 1), device)
            y = _tensor(y_grid.reshape(-1, 1), device)
            value = model(t, x, y)[:, 0].cpu().numpy()
            reshaped = value.reshape(grid_size, grid_size)
            if geometry_mask is not None:
                reshaped = np.where(geometry_mask, reshaped, np.nan)
            predictions.append(reshaped)
    return x_values, y_values, np.asarray(times), np.stack(predictions)


def save_result(
    output_dir: str | Path,
    config: ExperimentConfig,
    result: TrainingResult,
    *,
    prediction: np.ndarray | None = None,
    reference: ReferenceSolution | None = None,
) -> dict[str, float]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": result.model.state_dict(),
            "adaptive_weights": result.adaptive_weights,
            "rba_weights": result.rba_weights,
            "config_name": config.name,
            "paper_section": config.paper_section,
            "seed": config.seed,
        },
        directory / "model.pt",
    )
    metrics: dict[str, float] = {"elapsed_seconds": result.elapsed_seconds}
    (directory / "config.json").write_text(
        json.dumps(asdict(config), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if prediction is not None:
        np.save(directory / "prediction.npy", prediction)
    if prediction is not None and reference is not None:
        metrics.update(relative_errors(prediction, reference.values))
    (directory / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (directory / "history.json").write_text(
        json.dumps(result.history, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics
