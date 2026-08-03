from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from .config import AxisConstraintConfig, BoundaryConditionConfig, ExperimentConfig
from .equations import initial_condition, physical_dimension
from .geometry import (
    geometry_distance,
    geometry_normals,
    normalized_geometry_mask,
    sample_geometry_boundary,
)

BoundaryProfile = Callable[
    [ExperimentConfig, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    torch.Tensor,
]

_BOUNDARY_PROFILES: dict[str, BoundaryProfile] = {}

NonlinearBoundaryOperator = Callable[
    [
        ExperimentConfig,
        BoundaryConditionConfig,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
    ],
    torch.Tensor,
]

_NONLINEAR_BOUNDARY_OPERATORS: dict[str, NonlinearBoundaryOperator] = {}


def register_boundary_profile(name: str, profile: BoundaryProfile) -> None:
    """Register a named space-time boundary target for YAML configurations."""
    if not name or name in _BOUNDARY_PROFILES:
        raise ValueError(f"Boundary profile {name!r} is empty or already registered")
    _BOUNDARY_PROFILES[name] = profile


def register_nonlinear_boundary_operator(
    name: str,
    operator: NonlinearBoundaryOperator,
) -> None:
    """Register a nonlinear surface operator used by soft boundary enforcement."""
    if not name or name in _NONLINEAR_BOUNDARY_OPERATORS:
        raise ValueError(f"Boundary operator {name!r} is empty or already registered")
    _NONLINEAR_BOUNDARY_OPERATORS[name] = operator


def boundary_target(
    config: ExperimentConfig,
    boundary: BoundaryConditionConfig,
    t: torch.Tensor,
    x: torch.Tensor | None = None,
    y: torch.Tensor | None = None,
) -> torch.Tensor:
    if isinstance(boundary.value, str):
        profile = _BOUNDARY_PROFILES.get(boundary.value)
        if profile is None:
            raise ValueError(
                f"{config.name}: unknown boundary profile {boundary.value!r}"
            )
        value = profile(config, t, x, y)
        if value.shape != t.shape:
            raise ValueError(
                f"{config.name}: boundary profile {boundary.value!r} must match t.shape"
            )
        return value
    return torch.full_like(t, float(boundary.value))


def boundary_coefficients(boundary: BoundaryConditionConfig) -> tuple[float, float]:
    if boundary.kind == "dirichlet":
        return 1.0, 0.0
    if boundary.kind == "neumann":
        return 0.0, 1.0
    if boundary.kind == "robin":
        if boundary.alpha is None or boundary.beta is None:
            raise ValueError("Robin boundaries require alpha and beta")
        return boundary.alpha, boundary.beta
    raise ValueError(f"Unsupported boundary kind: {boundary.kind!r}")


def boundary_components(
    boundary: BoundaryConditionConfig,
    output_dim: int,
) -> tuple[int, ...]:
    return tuple(range(output_dim)) if boundary.components is None else boundary.components


def condition_for_component(
    conditions: Sequence[BoundaryConditionConfig],
    component: int,
    output_dim: int,
    *,
    enforcement: str | None = None,
) -> BoundaryConditionConfig | None:
    for condition in conditions:
        if enforcement is not None and condition.enforcement != enforcement:
            continue
        if component in boundary_components(condition, output_dim):
            return condition
    return None


def _normal_derivative(
    values: torch.Tensor,
    coordinate: torch.Tensor,
    side: str,
) -> torch.Tensor:
    sign = -1.0 if side == "lower" else 1.0
    if not values.requires_grad:
        return torch.zeros_like(values)
    derivatives = []
    for component in range(values.shape[1]):
        derivative = torch.autograd.grad(
            values[:, component : component + 1],
            coordinate,
            grad_outputs=torch.ones_like(values[:, component : component + 1]),
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )[0]
        if derivative is None:
            derivative = torch.zeros_like(coordinate)
        derivatives.append(sign * derivative)
    return torch.cat(derivatives, dim=1)


def apply_boundary_operator(
    values: torch.Tensor,
    coordinate: torch.Tensor,
    boundary: BoundaryConditionConfig,
    side: str,
) -> torch.Tensor:
    alpha, beta = boundary_coefficients(boundary)
    result = alpha * values
    if beta != 0.0:
        result = result + beta * _normal_derivative(values, coordinate, side)
    return result


def _apply_registered_nonlinear_operator(
    config: ExperimentConfig,
    boundary: BoundaryConditionConfig,
    values: torch.Tensor,
    normal_derivative: torch.Tensor,
    t: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor | None,
) -> torch.Tensor:
    assert boundary.operator is not None
    operator = _NONLINEAR_BOUNDARY_OPERATORS.get(boundary.operator)
    if operator is None:
        raise ValueError(
            f"{config.name}: unknown nonlinear boundary operator {boundary.operator!r}"
        )
    return operator(config, boundary, values, normal_derivative, t, x, y)


def apply_axis_operator(
    config: ExperimentConfig,
    values: torch.Tensor,
    coordinate: torch.Tensor,
    boundary: BoundaryConditionConfig,
    side: str,
    t: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor | None,
) -> torch.Tensor:
    if boundary.kind != "nonlinear":
        return apply_boundary_operator(values, coordinate, boundary, side)
    normal_derivative = _normal_derivative(values, coordinate, side)
    return _apply_registered_nonlinear_operator(
        config,
        boundary,
        values,
        normal_derivative,
        t,
        x,
        y,
    )


def surface_normal_derivative(
    config: ExperimentConfig,
    values: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    normal_x, normal_y = geometry_normals(config, x, y)
    derivatives = []
    for component in range(values.shape[1]):
        value = values[:, component : component + 1]
        x_gradient, y_gradient = torch.autograd.grad(
            value,
            (x, y),
            grad_outputs=torch.ones_like(value),
            create_graph=True,
            retain_graph=True,
        )
        derivatives.append(normal_x * x_gradient + normal_y * y_gradient)
    return torch.cat(derivatives, dim=1)


def apply_surface_operator(
    config: ExperimentConfig,
    values: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    boundary: BoundaryConditionConfig,
    t: torch.Tensor,
) -> torch.Tensor:
    if boundary.kind == "dirichlet":
        return values
    normal_derivative = surface_normal_derivative(config, values, x, y)
    if boundary.kind == "neumann":
        return normal_derivative
    if boundary.kind == "robin":
        if boundary.alpha is None or boundary.beta is None:
            raise ValueError("Robin boundaries require alpha and beta")
        return boundary.alpha * values + boundary.beta * normal_derivative
    if boundary.kind == "nonlinear":
        return _apply_registered_nonlinear_operator(
            config,
            boundary,
            values,
            normal_derivative,
            t,
            x,
            y,
        )
    raise ValueError(f"Unsupported surface boundary kind: {boundary.kind!r}")


def _cubic_robin_operator(
    config: ExperimentConfig,
    boundary: BoundaryConditionConfig,
    values: torch.Tensor,
    normal_derivative: torch.Tensor,
    t: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor | None,
) -> torch.Tensor:
    del config, t, x, y
    alpha = 1.0 if boundary.alpha is None else boundary.alpha
    beta = 1.0 if boundary.beta is None else boundary.beta
    return alpha * values.pow(3) + beta * normal_derivative


_NONLINEAR_BOUNDARY_OPERATORS["cubic_robin"] = _cubic_robin_operator


@dataclass(frozen=True)
class _ComponentAxisPlan:
    boundaries: tuple[tuple[str, BoundaryConditionConfig], ...]
    cardinal_coefficients: torch.Tensor


class ConstraintTransform(torch.nn.Module):
    """Apply exact component-wise linear constraints on 1D or rectangular domains."""

    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__()
        self.config = config
        self.output_dim = config.model.output_dim
        constraints = config.resolved_constraints
        self.axis_plans = {
            "x": self._axis_plans("x", constraints.x),
            "y": self._axis_plans("y", constraints.y),
        }
        self.legacy_dirichlet_pair = self._is_legacy_dirichlet_pair()

    def apply_surface(
        self,
        raw: torch.Tensor,
        base: torch.Tensor,
        t: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        initial: torch.Tensor,
    ) -> torch.Tensor:
        conditions = self.config.resolved_constraints.surface
        if not conditions:
            return base
        mask = normalized_geometry_mask(self.config, x, y)
        physical_dim = physical_dimension(self.config.equation)
        domain = self.config.domain
        components = []
        for component in range(self.output_dim):
            boundary = condition_for_component(
                conditions,
                component,
                self.output_dim,
                enforcement="hard",
            )
            if boundary is None:
                components.append(base[:, component : component + 1])
                continue
            target = boundary_target(self.config, boundary, t, x, y)
            if (
                self.config.resolved_constraints.initial.enforcement == "hard"
                and component < physical_dim
            ):
                elapsed = t - domain.t_min
                decay = torch.exp(-self.config.method.decay_rate * elapsed)
                t0 = torch.full_like(t, domain.t_min)
                target0 = boundary_target(self.config, boundary, t0, x, y)
                lift = (
                    decay * initial[:, component : component + 1]
                    + target
                    - decay * target0
                )
                time_mask = elapsed / domain.duration
            else:
                lift = target
                time_mask = torch.ones_like(t)
            components.append(
                lift
                + time_mask * mask * raw[:, component : component + 1]
            )
        return torch.cat(components, dim=1)

    def _axis_plans(
        self,
        axis_name: str,
        axis: AxisConstraintConfig | None,
    ) -> tuple[_ComponentAxisPlan | None, ...]:
        plans: list[_ComponentAxisPlan | None] = []
        for component in range(self.output_dim):
            boundaries = []
            if axis is not None and axis.type == "separated":
                for side, conditions in (("lower", axis.lower), ("upper", axis.upper)):
                    boundary = condition_for_component(
                        conditions,
                        component,
                        self.output_dim,
                        enforcement="hard",
                    )
                    if boundary is not None:
                        boundaries.append((side, boundary))
            if not boundaries:
                plans.append(None)
                continue
            plans.append(
                _ComponentAxisPlan(
                    boundaries=tuple(boundaries),
                    cardinal_coefficients=self._cardinal_coefficients(
                        axis_name, boundaries
                    ),
                )
            )
        return tuple(plans)

    def _axis_bounds(self, axis_name: str) -> tuple[float, float]:
        domain = self.config.domain
        if axis_name == "x":
            return domain.x_min, domain.x_max
        if domain.y_min is None or domain.y_max is None:
            raise ValueError("A y-axis constraint requires a 2D domain")
        return domain.y_min, domain.y_max

    def _cardinal_coefficients(
        self,
        axis_name: str,
        boundaries: list[tuple[str, BoundaryConditionConfig]],
    ) -> torch.Tensor:
        lower, upper = self._axis_bounds(axis_name)
        length = upper - lower
        rows = []
        for side, boundary in boundaries:
            alpha, beta = boundary_coefficients(boundary)
            if side == "lower":
                values = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
                derivatives = torch.tensor(
                    [0.0, -1.0 / length, 0.0, 0.0], dtype=torch.float64
                )
            else:
                values = torch.ones(4, dtype=torch.float64)
                derivatives = torch.tensor(
                    [0.0, 1.0 / length, 2.0 / length, 3.0 / length],
                    dtype=torch.float64,
                )
            rows.append(alpha * values + beta * derivatives)
        operator = torch.stack(rows)
        if torch.linalg.matrix_rank(operator) != len(boundaries):
            raise ValueError(
                f"{self.config.name}: {axis_name} boundary operators are linearly dependent"
            )
        return torch.linalg.pinv(operator)

    def _is_legacy_dirichlet_pair(self) -> bool:
        constraints = self.config.resolved_constraints
        axis = constraints.x
        if self.config.domain.is_2d or axis.type != "separated":
            return False
        if len(axis.lower) != 1 or len(axis.upper) != 1 or self.output_dim != 1:
            return False
        lower, upper = axis.lower[0], axis.upper[0]
        return (
            lower.kind == upper.kind == "dirichlet"
            and lower.enforcement == upper.enforcement == "hard"
            and boundary_components(lower, 1) == boundary_components(upper, 1) == (0,)
        )

    def apply_legacy_dirichlet(
        self,
        raw: torch.Tensor,
        t: torch.Tensor,
        x: torch.Tensor,
        initial: torch.Tensor,
    ) -> torch.Tensor:
        axis = self.config.resolved_constraints.x
        lower_boundary, upper_boundary = axis.lower[0], axis.upper[0]
        domain = self.config.domain
        s = (x - domain.x_min) / domain.period
        left_x = torch.full_like(x, domain.x_min)
        right_x = torch.full_like(x, domain.x_max)
        left = boundary_target(self.config, lower_boundary, t, left_x)
        right = boundary_target(self.config, upper_boundary, t, right_x)
        if self.config.resolved_constraints.initial.enforcement == "hard":
            t0 = torch.full_like(t, domain.t_min)
            left0 = boundary_target(self.config, lower_boundary, t0, left_x)
            right0 = boundary_target(self.config, upper_boundary, t0, right_x)
            elapsed = t - domain.t_min
            decay = torch.exp(-self.config.method.decay_rate * elapsed)
            lift = (
                decay * initial
                + (1.0 - s) * (left - decay * left0)
                + s * (right - decay * right0)
            )
            time_mask = elapsed / domain.duration
        else:
            lift = (1.0 - s) * left + s * right
            time_mask = torch.ones_like(t)
        space_mask = 4.0 * s * (1.0 - s)
        return lift + time_mask * space_mask * raw

    def apply_axis(
        self,
        axis_name: str,
        source: torch.Tensor,
        source_function: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor
        ],
        t: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor | None,
    ) -> torch.Tensor:
        plans = self.axis_plans[axis_name]
        if not any(plan is not None for plan in plans):
            return source
        lower, upper = self._axis_bounds(axis_name)
        coordinate = x if axis_name == "x" else y
        if coordinate is None:
            raise ValueError("A y-axis transform requires y coordinates")
        normalized = (coordinate - lower) / (upper - lower)
        polynomials = torch.cat(
            (
                torch.ones_like(normalized),
                normalized,
                normalized.square(),
                normalized.pow(3),
            ),
            dim=1,
        )
        constrained_components = []
        for component, plan in enumerate(plans):
            component_value = source[:, component : component + 1]
            if plan is None:
                constrained_components.append(component_value)
                continue
            cardinal = polynomials @ plan.cardinal_coefficients.to(
                device=coordinate.device,
                dtype=coordinate.dtype,
            )
            for index, (side, boundary) in enumerate(plan.boundaries):
                _, beta = boundary_coefficients(boundary)
                bound = lower if side == "lower" else upper
                outer_grad_enabled = torch.is_grad_enabled()
                context = torch.enable_grad() if beta != 0.0 else torch.no_grad()
                if beta == 0.0 and outer_grad_enabled:
                    context = torch.enable_grad()
                with context:
                    boundary_coordinate = torch.full_like(
                        coordinate,
                        bound,
                        requires_grad=beta != 0.0,
                    )
                    boundary_x = boundary_coordinate if axis_name == "x" else x
                    boundary_y = boundary_coordinate if axis_name == "y" else y
                    boundary_values = source_function(t, boundary_x, boundary_y)
                    actual = apply_boundary_operator(
                        boundary_values[:, component : component + 1],
                        boundary_coordinate,
                        boundary,
                        side,
                    )
                if not outer_grad_enabled:
                    actual = actual.detach()
                target = boundary_target(
                    self.config,
                    boundary,
                    t,
                    boundary_x,
                    boundary_y,
                )
                component_value = component_value + cardinal[:, index : index + 1] * (
                    target - actual
                )
            constrained_components.append(component_value)
        return torch.cat(constrained_components, dim=1)


def _axis_conditions(
    config: ExperimentConfig,
) -> tuple[tuple[str, AxisConstraintConfig], ...]:
    constraints = config.resolved_constraints
    axes = [("x", constraints.x)]
    if constraints.y is not None:
        axes.append(("y", constraints.y))
    return tuple(axes)


def _boundary_coordinates(
    config: ExperimentConfig,
    axis_name: str,
    side: str,
    count: int,
    *,
    requires_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    domain = config.domain
    t = torch.full((count, 1), domain.t_min, dtype=torch.float64)
    if axis_name == "x":
        bound = domain.x_min if side == "lower" else domain.x_max
        x = torch.full((count, 1), bound, dtype=torch.float64, requires_grad=requires_grad)
        y = None
        if domain.is_2d:
            assert domain.y_min is not None and domain.y_max is not None
            y = torch.linspace(domain.y_min, domain.y_max, count, dtype=torch.float64).reshape(
                -1, 1
            )
        return t, x, y, x
    assert domain.y_min is not None and domain.y_max is not None
    bound = domain.y_min if side == "lower" else domain.y_max
    x = torch.linspace(domain.x_min, domain.x_max, count, dtype=torch.float64).reshape(
        -1, 1
    )
    y = torch.full((count, 1), bound, dtype=torch.float64, requires_grad=requires_grad)
    return t, x, y, y


def validate_constraint_compatibility(
    config: ExperimentConfig,
    tolerance: float = 2e-5,
) -> None:
    """Check hard IC/BC traces and 2D corner data before training."""
    constraints = config.resolved_constraints
    physical_dim = physical_dimension(config.equation)
    if constraints.surface and config.geometry is None:
        raise ValueError(f"{config.name}: surface constraints require an implicit geometry")
    geometry_points: np.ndarray | None = None
    if config.geometry is not None:
        geometry_points = sample_geometry_boundary(
            config,
            32,
            np.random.default_rng(config.seed),
        )
        geometry_x = torch.tensor(geometry_points[:, 0:1], dtype=torch.float64)
        geometry_y = torch.tensor(geometry_points[:, 1:2], dtype=torch.float64)
        distance = geometry_distance(config, geometry_x, geometry_y)
        if not torch.allclose(
            distance,
            torch.zeros_like(distance),
            atol=tolerance,
            rtol=tolerance,
        ):
            raise ValueError(
                f"{config.name}: geometry boundary sampler does not match its "
                "implicit distance function"
            )
    for boundary in constraints.surface:
        if boundary.enforcement == "hard" and boundary.kind != "dirichlet":
            raise ValueError(
                f"{config.name}: curved hard constraints currently support "
                "Dirichlet only"
            )
    nonlinear_conditions = list(constraints.surface)
    for _, axis in _axis_conditions(config):
        nonlinear_conditions.extend(axis.lower)
        nonlinear_conditions.extend(axis.upper)
    for boundary in nonlinear_conditions:
        if (
            boundary.kind == "nonlinear"
            and boundary.operator not in _NONLINEAR_BOUNDARY_OPERATORS
        ):
            raise ValueError(
                f"{config.name}: unknown nonlinear boundary operator "
                f"{boundary.operator!r}"
            )
    if constraints.initial.enforcement == "hard":
        for axis_name, axis in _axis_conditions(config):
            if axis.type != "separated":
                continue
            for side, conditions in (("lower", axis.lower), ("upper", axis.upper)):
                for boundary in conditions:
                    if boundary.enforcement != "hard":
                        continue
                    _, beta = boundary_coefficients(boundary)
                    t, x, y, coordinate = _boundary_coordinates(
                        config,
                        axis_name,
                        side,
                        9 if config.domain.is_2d else 1,
                        requires_grad=beta != 0.0,
                    )
                    initial = initial_condition(config, x, y)
                    target = boundary_target(config, boundary, t, x, y)
                    for component in boundary_components(boundary, config.model.output_dim):
                        if component >= physical_dim:
                            continue
                        actual = apply_boundary_operator(
                            initial[:, component : component + 1],
                            coordinate,
                            boundary,
                            side,
                        )
                        if not torch.allclose(actual, target, atol=tolerance, rtol=tolerance):
                            raise ValueError(
                                f"{config.name}: initial condition component {component} is "
                                f"incompatible with the hard {axis_name} {side} "
                                f"{boundary.kind} boundary at t_min"
                            )

        if config.geometry is not None:
            assert geometry_points is not None
            points = geometry_points
            t = torch.full(
                (len(points), 1),
                config.domain.t_min,
                dtype=torch.float64,
            )
            x = torch.tensor(points[:, 0:1], dtype=torch.float64)
            y = torch.tensor(points[:, 1:2], dtype=torch.float64)
            initial = initial_condition(config, x, y)
            for boundary in constraints.surface:
                if boundary.enforcement != "hard":
                    continue
                target = boundary_target(config, boundary, t, x, y)
                for component in boundary_components(
                    boundary,
                    config.model.output_dim,
                ):
                    if component >= physical_dim:
                        continue
                    if not torch.allclose(
                        initial[:, component : component + 1],
                        target,
                        atol=tolerance,
                        rtol=tolerance,
                    ):
                        raise ValueError(
                            f"{config.name}: initial condition component {component} "
                            "is incompatible with the hard surface Dirichlet boundary "
                            "at t_min"
                        )

    if not config.domain.is_2d:
        return
    assert constraints.y is not None
    _validate_2d_corner_compatibility(config, constraints.x, constraints.y, tolerance)
    _validate_periodic_target_compatibility(config, constraints.x, constraints.y, tolerance)


def _validate_2d_corner_compatibility(
    config: ExperimentConfig,
    x_axis: AxisConstraintConfig,
    y_axis: AxisConstraintConfig,
    tolerance: float,
) -> None:
    if x_axis.type != "separated" or y_axis.type != "separated":
        return
    domain = config.domain
    assert domain.y_min is not None and domain.y_max is not None
    t = torch.linspace(domain.t_min, domain.t_max, 3, dtype=torch.float64).reshape(-1, 1)
    for x_side, x_conditions in (("lower", x_axis.lower), ("upper", x_axis.upper)):
        for y_side, y_conditions in (("lower", y_axis.lower), ("upper", y_axis.upper)):
            x_value = domain.x_min if x_side == "lower" else domain.x_max
            y_value = domain.y_min if y_side == "lower" else domain.y_max
            for component in range(config.model.output_dim):
                x_boundary = condition_for_component(
                    x_conditions,
                    component,
                    config.model.output_dim,
                    enforcement="hard",
                )
                y_boundary = condition_for_component(
                    y_conditions,
                    component,
                    config.model.output_dim,
                    enforcement="hard",
                )
                if x_boundary is None or y_boundary is None:
                    continue
                _, x_beta = boundary_coefficients(x_boundary)
                _, y_beta = boundary_coefficients(y_boundary)
                x_for_y = torch.full_like(t, x_value, requires_grad=x_beta != 0.0)
                y_for_x = torch.full_like(t, y_value, requires_grad=y_beta != 0.0)
                x_target = boundary_target(config, x_boundary, t, x_for_y, y_for_x)
                y_on_x_target = apply_boundary_operator(
                    x_target,
                    y_for_x,
                    y_boundary,
                    y_side,
                )
                x_for_y = torch.full_like(t, x_value, requires_grad=x_beta != 0.0)
                y_for_x = torch.full_like(t, y_value, requires_grad=y_beta != 0.0)
                y_target = boundary_target(config, y_boundary, t, x_for_y, y_for_x)
                x_on_y_target = apply_boundary_operator(
                    y_target,
                    x_for_y,
                    x_boundary,
                    x_side,
                )
                if not torch.allclose(
                    y_on_x_target,
                    x_on_y_target,
                    atol=tolerance,
                    rtol=tolerance,
                ):
                    raise ValueError(
                        f"{config.name}: incompatible hard boundary data at the "
                        f"{x_side}-{y_side} corner for component {component}"
                    )


def _validate_periodic_target_compatibility(
    config: ExperimentConfig,
    x_axis: AxisConstraintConfig,
    y_axis: AxisConstraintConfig,
    tolerance: float,
) -> None:
    domain = config.domain
    assert domain.y_min is not None and domain.y_max is not None
    t = torch.linspace(domain.t_min, domain.t_max, 3, dtype=torch.float64).reshape(-1, 1)
    cases = []
    if x_axis.type == "periodic" and x_axis.enforcement == "hard" and y_axis.type == "separated":
        cases.append(("x", y_axis))
    if y_axis.type == "periodic" and y_axis.enforcement == "hard" and x_axis.type == "separated":
        cases.append(("y", x_axis))
    for periodic_axis, separated_axis in cases:
        for separated_side, conditions in (
            ("lower", separated_axis.lower),
            ("upper", separated_axis.upper),
        ):
            for boundary in conditions:
                if boundary.enforcement != "hard":
                    continue
                if periodic_axis == "x":
                    y_value = (
                        domain.y_min if separated_side == "lower" else domain.y_max
                    )
                    y = torch.full_like(t, y_value)
                    lower_coordinate = torch.full_like(
                        t, domain.x_min, requires_grad=True
                    )
                    upper_coordinate = torch.full_like(
                        t, domain.x_max, requires_grad=True
                    )
                    lower = boundary_target(
                        config,
                        boundary,
                        t,
                        lower_coordinate,
                        y,
                    )
                    upper = boundary_target(
                        config,
                        boundary,
                        t,
                        upper_coordinate,
                        y,
                    )
                else:
                    x_value = (
                        domain.x_min if separated_side == "lower" else domain.x_max
                    )
                    x = torch.full_like(t, x_value)
                    lower_coordinate = torch.full_like(
                        t, domain.y_min, requires_grad=True
                    )
                    upper_coordinate = torch.full_like(
                        t, domain.y_max, requires_grad=True
                    )
                    lower = boundary_target(
                        config,
                        boundary,
                        t,
                        x,
                        lower_coordinate,
                    )
                    upper = boundary_target(
                        config,
                        boundary,
                        t,
                        x,
                        upper_coordinate,
                    )
                if not torch.allclose(lower, upper, atol=tolerance, rtol=tolerance):
                    raise ValueError(
                        f"{config.name}: hard boundary target is not periodic in "
                        f"the {periodic_axis} direction"
                    )
                lower_derivative = _normal_derivative(
                    lower,
                    lower_coordinate,
                    "upper",
                )
                upper_derivative = _normal_derivative(
                    upper,
                    upper_coordinate,
                    "upper",
                )
                if not torch.allclose(
                    lower_derivative,
                    upper_derivative,
                    atol=tolerance,
                    rtol=tolerance,
                ):
                    raise ValueError(
                        f"{config.name}: hard boundary target derivative is not "
                        f"periodic in the {periodic_axis} direction"
                    )


ConstraintTransform1D = ConstraintTransform
validate_corner_compatibility = validate_constraint_compatibility
