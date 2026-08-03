from dataclasses import replace
from pathlib import Path

import pytest
import torch

from hcpinns.config import (
    AxisConstraintConfig,
    BoundaryConditionConfig,
    ConstraintConfig,
    InitialConstraintConfig,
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
BASE_CONFIG = ROOT / "configs" / "benchmarks" / "ac_case1.yaml"


def _config_with_boundaries(
    lower: BoundaryConditionConfig,
    upper: BoundaryConditionConfig,
    *,
    initial: str = "hard",
):
    config = load_config(BASE_CONFIG)
    return replace(
        config,
        name="constraint_test",
        constraints=ConstraintConfig(
            initial=InitialConstraintConfig(enforcement=initial),
            x=AxisConstraintConfig(
                type="separated",
                lower=(lower,),
                upper=(upper,),
            ),
        ),
    )


def _operator_at_boundary(
    config,
    model,
    boundary: BoundaryConditionConfig,
    side: str,
    t: torch.Tensor,
) -> torch.Tensor:
    bound = config.domain.x_min if side == "lower" else config.domain.x_max
    x = torch.full_like(t, bound, requires_grad=True)
    values = model(t, x)
    return apply_boundary_operator(values, x, boundary, side)


def test_mixed_dirichlet_neumann_constraints_are_exact() -> None:
    lower = BoundaryConditionConfig(kind="dirichlet", value=-1.0)
    upper = BoundaryConditionConfig(kind="neumann", value=-2.0)
    config = _config_with_boundaries(lower, upper)
    config.validate()
    model = build_model(config, torch.device("cpu"))
    t = torch.linspace(0.0, 1.0, 7).reshape(-1, 1)

    for side, boundary in (("lower", lower), ("upper", upper)):
        actual = _operator_at_boundary(config, model, boundary, side, t)
        expected = boundary_target(config, boundary, t)
        assert torch.allclose(actual, expected, atol=2e-5, rtol=2e-5)

    x = torch.linspace(-1.0, 1.0, 9).reshape(-1, 1)
    t0 = torch.zeros_like(x)
    assert torch.allclose(model(t0, x), initial_condition(config, x), atol=1e-6)

    interior_t = torch.tensor([[0.2], [0.7]], requires_grad=True)
    interior_x = torch.tensor([[-0.4], [0.3]], requires_grad=True)
    equation_residual = residuals(config, model, interior_t, interior_x)
    equation_residual.square().mean().backward()


def test_robin_constraints_are_exact() -> None:
    # For u0=x^2 cos(pi*x), both outward derivatives equal -2 at x=+-1.
    robin = BoundaryConditionConfig(
        kind="robin",
        alpha=0.5,
        beta=0.25,
        value=-1.0,
    )
    config = _config_with_boundaries(robin, robin)
    model = build_model(config, torch.device("cpu"))
    t = torch.linspace(0.0, 1.0, 5).reshape(-1, 1)
    for side in ("lower", "upper"):
        actual = _operator_at_boundary(config, model, robin, side, t)
        assert torch.allclose(actual, torch.full_like(t, -1.0), atol=2e-5, rtol=2e-5)
    with torch.no_grad():
        prediction = model(t, torch.zeros_like(t))
    assert not prediction.requires_grad


def test_time_dependent_dirichlet_profile_is_exact() -> None:
    profile_name = "test_linear_dirichlet"
    register_boundary_profile(
        profile_name,
        lambda config, t, x, y: -1.0 + 0.25 * t,
    )
    boundary = BoundaryConditionConfig(kind="dirichlet", value=profile_name)
    config = _config_with_boundaries(boundary, boundary)
    model = build_model(config, torch.device("cpu"))
    t = torch.linspace(0.0, 1.0, 5).reshape(-1, 1)
    expected = -1.0 + 0.25 * t
    left = torch.full_like(t, -1.0)
    right = torch.full_like(t, 1.0)
    assert torch.allclose(model(t, left), expected, atol=1e-6)
    assert torch.allclose(model(t, right), expected, atol=1e-6)


def test_incompatible_initial_and_hard_boundary_is_rejected() -> None:
    incompatible = BoundaryConditionConfig(kind="dirichlet", value=0.0)
    config = _config_with_boundaries(incompatible, incompatible)
    with pytest.raises(ValueError, match="incompatible"):
        build_model(config, torch.device("cpu"))


def test_soft_boundary_loss_uses_separated_boundary_specification() -> None:
    lower = BoundaryConditionConfig(
        kind="dirichlet", enforcement="soft", value=0.0
    )
    upper = BoundaryConditionConfig(
        kind="robin",
        enforcement="soft",
        alpha=1.0,
        beta=0.5,
        value=0.0,
    )
    config = _config_with_boundaries(lower, upper)
    trainer = Trainer(
        config,
        torch.device("cpu"),
        RuntimeOptions(adam_steps=0, lbfgs_steps=0, interior_points=4),
    )
    loss = trainer._soft_constraint_loss()
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    loss.backward()
