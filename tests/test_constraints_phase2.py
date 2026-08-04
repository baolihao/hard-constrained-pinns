import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from conftest import EXACTNESS_TOLERANCE, NETWORK_SEEDS

from hcpinns.config import (
    AxisConstraintConfig,
    BoundaryConditionConfig,
    ConstraintConfig,
    InitialConstraintConfig,
    SamplingConfig,
    load_config,
)
from hcpinns.constraints import (
    apply_boundary_operator,
    boundary_target,
    register_boundary_profile,
)
from hcpinns.equations import initial_condition, residuals
from hcpinns.models import build_model
from hcpinns.training import RuntimeOptions, Trainer

ROOT = Path(__file__).resolve().parents[1]


def _condition(
    kind: str,
    component: int,
    value: float | str,
    *,
    alpha: float | None = None,
    beta: float | None = None,
    enforcement: str = "hard",
) -> BoundaryConditionConfig:
    return BoundaryConditionConfig(
        kind=kind,
        enforcement=enforcement,
        value=value,
        alpha=alpha,
        beta=beta,
        components=(component,),
    )


def _boundary_operator(
    config,
    model,
    boundary: BoundaryConditionConfig,
    axis_name: str,
    side: str,
    t: torch.Tensor,
    tangent: torch.Tensor | None = None,
) -> torch.Tensor:
    if axis_name == "x":
        bound = config.domain.x_min if side == "lower" else config.domain.x_max
        coordinate = torch.full_like(t, bound, requires_grad=True)
        x, y = coordinate, tangent
    else:
        assert config.domain.y_min is not None and config.domain.y_max is not None
        bound = config.domain.y_min if side == "lower" else config.domain.y_max
        coordinate = torch.full_like(t, bound, requires_grad=True)
        x, y = tangent, coordinate
    values = model(t, x, y)
    component = 0 if boundary.components is None else boundary.components[0]
    return apply_boundary_operator(
        values[:, component : component + 1],
        coordinate,
        boundary,
        side,
    )


def test_component_wise_system_boundaries_are_exact(float64_default) -> None:
    base = load_config(
        ROOT / "configs" / "supplementary" / "gray_scott_mixed.yaml"
    )
    lower_u, lower_v = base.resolved_constraints.x.lower
    upper_u, upper_v = base.resolved_constraints.x.upper
    for seed in NETWORK_SEEDS:
        config = replace(base, seed=seed)
        model = build_model(config, torch.device("cpu"))
        t = torch.linspace(0.0, 2.0, 5).reshape(-1, 1)
        for side, conditions in (
            ("lower", (lower_u, lower_v)),
            ("upper", (upper_u, upper_v)),
        ):
            for boundary in conditions:
                actual = _boundary_operator(config, model, boundary, "x", side, t)
                expected = boundary_target(config, boundary, t)
                assert torch.allclose(
                    actual, expected, atol=EXACTNESS_TOLERANCE, rtol=0.0
                )

        x = torch.linspace(-40.0, 40.0, 5).reshape(-1, 1)
        t0 = torch.zeros_like(x)
        assert torch.allclose(
            model(t0, x),
            initial_condition(config, x),
            atol=EXACTNESS_TOLERANCE,
            rtol=0.0,
        )


def test_auxiliary_output_can_have_an_independent_boundary(float64_default) -> None:
    base = load_config(ROOT / "configs" / "benchmarks" / "cahn_hilliard.yaml")
    physical = _condition("neumann", 0, 0.0)
    auxiliary = _condition("dirichlet", 1, 0.0)
    for seed in NETWORK_SEEDS:
        config = replace(
            base,
            name="cahn_hilliard_component_boundaries",
            seed=seed,
            constraints=ConstraintConfig(
                initial=InitialConstraintConfig(enforcement="hard"),
                x=AxisConstraintConfig(
                    type="separated",
                    lower=(physical, auxiliary),
                    upper=(physical, auxiliary),
                ),
            ),
        )
        model = build_model(config, torch.device("cpu"))
        t = torch.linspace(0.0, 1.0, 4).reshape(-1, 1)
        for side in ("lower", "upper"):
            for boundary in (physical, auxiliary):
                actual = _boundary_operator(config, model, boundary, "x", side, t)
                assert torch.allclose(
                    actual,
                    torch.zeros_like(t),
                    atol=EXACTNESS_TOLERANCE,
                    rtol=0.0,
                )
    interior_t = torch.tensor([[0.2], [0.7]], requires_grad=True)
    interior_x = torch.tensor([[-0.4], [0.3]], requires_grad=True)
    value = residuals(config, model, interior_t, interior_x)
    value.square().mean().backward()


def test_2d_periodic_x_and_dirichlet_y_are_exact(float64_default) -> None:
    profile_name = "test_ac2d_y_trace"

    def y_trace(config, t, x, y):
        if x is None:
            raise ValueError("The AC 2D boundary profile requires x")
        return torch.sin(4.0 * math.pi * x)

    register_boundary_profile(profile_name, y_trace)
    base = load_config(ROOT / "configs" / "supplementary" / "ac_2d.yaml")
    y_boundary = BoundaryConditionConfig(kind="dirichlet", value=profile_name)
    for seed in NETWORK_SEEDS:
        config = replace(
            base,
            name="ac_2d_periodic_x_dirichlet_y",
            seed=seed,
            constraints=ConstraintConfig(
                initial=InitialConstraintConfig(enforcement="hard"),
                x=AxisConstraintConfig(type="periodic", enforcement="hard"),
                y=AxisConstraintConfig(
                    type="separated",
                    lower=(y_boundary,),
                    upper=(y_boundary,),
                ),
            ),
        )
        config.validate()
        model = build_model(config, torch.device("cpu"))
        t = torch.linspace(0.0, 1.0, 5).reshape(-1, 1)
        # Deliberately off-grid: a uniform sample of [-1, 1] lands on the zeros
        # of sin(4*pi*x) and would hide a wrong y trace.
        x = torch.linspace(-0.83, 0.79, 5).reshape(-1, 1)
        y = torch.linspace(-0.7, 0.7, 5).reshape(-1, 1)
        x_lower = torch.full_like(x, -1.0)
        x_upper = torch.full_like(x, 1.0)
        assert torch.allclose(
            model(t, x_lower, y),
            model(t, x_upper, y),
            atol=EXACTNESS_TOLERANCE,
            rtol=0.0,
        )
        for side in ("lower", "upper"):
            actual = _boundary_operator(config, model, y_boundary, "y", side, t, x)
            expected = boundary_target(config, y_boundary, t, x, None)
            assert torch.allclose(
                actual, expected, atol=EXACTNESS_TOLERANCE, rtol=0.0
            )

        t0 = torch.zeros_like(t)
        assert torch.allclose(
            model(t0, x, y),
            initial_condition(config, x, y),
            atol=EXACTNESS_TOLERANCE,
            rtol=0.0,
        )
    interior_t = torch.tensor([[0.2], [0.7]], requires_grad=True)
    interior_x = torch.tensor([[-0.4], [0.3]], requires_grad=True)
    interior_y = torch.tensor([[0.2], [-0.5]], requires_grad=True)
    value = residuals(config, model, interior_t, interior_x, interior_y)
    value.square().mean().backward()


def test_2d_dirichlet_x_and_neumann_y_are_exact(float64_default) -> None:
    base = load_config(
        ROOT / "configs" / "supplementary" / "ac_2d_mixed.yaml"
    )
    constraints = base.resolved_constraints
    assert constraints.y is not None
    x_boundary = constraints.x.lower[0]
    y_boundary = constraints.y.lower[0]
    for seed in NETWORK_SEEDS:
        config = replace(base, seed=seed)
        model = build_model(config, torch.device("cpu"))
        t = torch.linspace(0.0, 1.0, 4).reshape(-1, 1)
        tangent = torch.linspace(-0.83, 0.79, 4).reshape(-1, 1)
        for side in ("lower", "upper"):
            x_actual = _boundary_operator(
                config, model, x_boundary, "x", side, t, tangent
            )
            y_actual = _boundary_operator(
                config, model, y_boundary, "y", side, t, tangent
            )
            assert torch.allclose(
                x_actual, torch.zeros_like(t), atol=EXACTNESS_TOLERANCE, rtol=0.0
            )
            assert torch.allclose(
                y_actual, torch.zeros_like(t), atol=EXACTNESS_TOLERANCE, rtol=0.0
            )


def test_2d_soft_boundaries_use_the_same_component_specification() -> None:
    config = load_config(ROOT / "configs" / "supplementary" / "ac_2d.yaml")
    x_boundary = BoundaryConditionConfig(
        kind="dirichlet", enforcement="soft", value=0.0
    )
    y_boundary = BoundaryConditionConfig(
        kind="robin",
        enforcement="soft",
        value=0.0,
        alpha=1.0,
        beta=0.25,
    )
    config = replace(
        config,
        name="ac_2d_soft_rectangular",
        constraints=ConstraintConfig(
            initial=InitialConstraintConfig(enforcement="hard"),
            x=AxisConstraintConfig(
                type="separated",
                lower=(x_boundary,),
                upper=(x_boundary,),
            ),
            y=AxisConstraintConfig(
                type="separated",
                lower=(y_boundary,),
                upper=(y_boundary,),
            ),
        ),
        sampling=SamplingConfig(interior=4, initial=4, boundary=4),
    )
    trainer = Trainer(
        config,
        torch.device("cpu"),
        RuntimeOptions(adam_steps=0, lbfgs_steps=0, interior_points=4),
    )
    loss = trainer._soft_constraint_loss()
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    loss.backward()


def test_incompatible_2d_corner_data_is_rejected() -> None:
    config = load_config(ROOT / "configs" / "supplementary" / "ac_2d.yaml")
    zero = BoundaryConditionConfig(kind="dirichlet", value=0.0)
    one = BoundaryConditionConfig(kind="dirichlet", value=1.0)
    config = replace(
        config,
        name="incompatible_2d_corners",
        constraints=ConstraintConfig(
            initial=InitialConstraintConfig(enforcement="soft"),
            x=AxisConstraintConfig(type="separated", lower=(zero,), upper=(zero,)),
            y=AxisConstraintConfig(type="separated", lower=(one,), upper=(one,)),
        ),
    )
    with pytest.raises(ValueError, match="incompatible hard boundary data"):
        build_model(config, torch.device("cpu"))


def test_boundary_data_aliased_by_a_uniform_grid_is_still_rejected() -> None:
    """Regression: compatibility sampling must not alias against the initial data.

    The 2D Allen-Cahn initial condition is ``sin(4*pi*x)*cos(4*pi*y)``, whose trace
    on ``y = +-1`` is ``sin(4*pi*x)``. That vanishes at every point of
    ``linspace(-1, 1, 9)``, so a uniform grid of that size accepted a constant-zero
    Dirichlet target even though the true trace is not zero.
    """
    config = load_config(ROOT / "configs" / "supplementary" / "ac_2d.yaml")
    wrong = BoundaryConditionConfig(kind="dirichlet", value=0.0)
    config = replace(
        config,
        name="ac_2d_aliased_y_trace",
        constraints=ConstraintConfig(
            initial=InitialConstraintConfig(enforcement="hard"),
            x=AxisConstraintConfig(type="periodic", enforcement="hard"),
            y=AxisConstraintConfig(
                type="separated",
                lower=(wrong,),
                upper=(wrong,),
            ),
        ),
    )
    with pytest.raises(ValueError, match="incompatible with the hard y"):
        build_model(config, torch.device("cpu"))


def test_nonperiodic_trace_on_a_periodic_axis_is_rejected() -> None:
    profile_name = "test_nonperiodic_derivative_trace"

    def nonperiodic_derivative(config, t, x, y):
        if x is None:
            raise ValueError("This profile requires x")
        return 1.0 - x.square()

    register_boundary_profile(profile_name, nonperiodic_derivative)
    config = load_config(ROOT / "configs" / "supplementary" / "ac_2d.yaml")
    boundary = BoundaryConditionConfig(kind="dirichlet", value=profile_name)
    config = replace(
        config,
        name="nonperiodic_boundary_trace",
        constraints=ConstraintConfig(
            initial=InitialConstraintConfig(enforcement="soft"),
            x=AxisConstraintConfig(type="periodic", enforcement="hard"),
            y=AxisConstraintConfig(
                type="separated",
                lower=(boundary,),
                upper=(boundary,),
            ),
        ),
    )
    with pytest.raises(ValueError, match="derivative is not periodic"):
        build_model(config, torch.device("cpu"))
