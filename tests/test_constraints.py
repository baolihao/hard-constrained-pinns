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
    seed: int | None = None,
):
    config = load_config(BASE_CONFIG)
    return replace(
        config,
        name="constraint_test",
        seed=config.seed if seed is None else seed,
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


def test_mixed_dirichlet_neumann_constraints_are_exact(float64_default) -> None:
    lower = BoundaryConditionConfig(kind="dirichlet", value=-1.0)
    upper = BoundaryConditionConfig(kind="neumann", value=-2.0)
    for seed in NETWORK_SEEDS:
        config = _config_with_boundaries(lower, upper, seed=seed)
        config.validate()
        model = build_model(config, torch.device("cpu"))
        t = torch.linspace(0.0, 1.0, 7).reshape(-1, 1)

        for side, boundary in (("lower", lower), ("upper", upper)):
            actual = _operator_at_boundary(config, model, boundary, side, t)
            expected = boundary_target(config, boundary, t)
            assert torch.allclose(actual, expected, atol=EXACTNESS_TOLERANCE, rtol=0.0)

        x = torch.linspace(-1.0, 1.0, 9).reshape(-1, 1)
        t0 = torch.zeros_like(x)
        assert torch.allclose(
            model(t0, x),
            initial_condition(config, x),
            atol=EXACTNESS_TOLERANCE,
            rtol=0.0,
        )

    interior_t = torch.tensor([[0.2], [0.7]], requires_grad=True)
    interior_x = torch.tensor([[-0.4], [0.3]], requires_grad=True)
    equation_residual = residuals(config, model, interior_t, interior_x)
    equation_residual.square().mean().backward()


def test_general_dirichlet_pair_is_exact_on_the_cardinal_path(float64_default) -> None:
    """Exercise the general correction for a Dirichlet/Dirichlet pair.

    The 1D scalar case is captured by the legacy Section 4.10 lift, so without a
    multi-component configuration the most common boundary combination would
    never touch ``ConstraintTransform.apply_axis``.
    """
    config = load_config(ROOT / "configs" / "benchmarks" / "cahn_hilliard.yaml")
    lower = BoundaryConditionConfig(kind="dirichlet", value=0.0, components=(1,))
    upper = BoundaryConditionConfig(kind="dirichlet", value=0.0, components=(1,))
    for seed in NETWORK_SEEDS:
        constrained = replace(
            config,
            name="cahn_hilliard_general_dirichlet_pair",
            seed=seed,
            constraints=ConstraintConfig(
                initial=InitialConstraintConfig(enforcement="hard"),
                x=AxisConstraintConfig(
                    type="separated", lower=(lower,), upper=(upper,)
                ),
            ),
        )
        model = build_model(constrained, torch.device("cpu"))
        assert not model.constraint_transform.legacy_dirichlet_pair
        t = torch.linspace(0.0, 1.0, 5).reshape(-1, 1)
        for side in ("lower", "upper"):
            bound = -1.0 if side == "lower" else 1.0
            x = torch.full_like(t, bound, requires_grad=True)
            auxiliary = model(t, x)[:, 1:2]
            assert torch.allclose(
                auxiliary,
                torch.zeros_like(t),
                atol=EXACTNESS_TOLERANCE,
                rtol=0.0,
            )


def test_legacy_and_general_paths_are_dispatched_as_documented() -> None:
    """Pin which configurations take the published Section 4.10 lift."""
    dirichlet = BoundaryConditionConfig(kind="dirichlet", value=-1.0)
    scalar = _config_with_boundaries(dirichlet, dirichlet)
    assert build_model(scalar, torch.device("cpu")).constraint_transform.legacy_dirichlet_pair

    published = load_config(ROOT / "configs" / "supplementary" / "ac_dirichlet.yaml")
    assert build_model(
        published, torch.device("cpu")
    ).constraint_transform.legacy_dirichlet_pair

    neumann = BoundaryConditionConfig(kind="neumann", value=-2.0)
    mixed = _config_with_boundaries(dirichlet, neumann)
    assert not build_model(
        mixed, torch.device("cpu")
    ).constraint_transform.legacy_dirichlet_pair


def test_robin_constraints_are_exact(float64_default) -> None:
    # For u0=x^2 cos(pi*x), both outward derivatives equal -2 at x=+-1.
    robin = BoundaryConditionConfig(
        kind="robin",
        alpha=0.5,
        beta=0.25,
        value=-1.0,
    )
    for seed in NETWORK_SEEDS:
        config = _config_with_boundaries(robin, robin, seed=seed)
        model = build_model(config, torch.device("cpu"))
        t = torch.linspace(0.0, 1.0, 5).reshape(-1, 1)
        for side in ("lower", "upper"):
            actual = _operator_at_boundary(config, model, robin, side, t)
            assert torch.allclose(
                actual,
                torch.full_like(t, -1.0),
                atol=EXACTNESS_TOLERANCE,
                rtol=0.0,
            )
    with torch.no_grad():
        prediction = model(t, torch.zeros_like(t))
    assert not prediction.requires_grad


def test_time_dependent_dirichlet_profile_is_exact(float64_default) -> None:
    profile_name = "test_linear_dirichlet"
    register_boundary_profile(
        profile_name,
        lambda config, t, x, y: -1.0 + 0.25 * t,
    )
    boundary = BoundaryConditionConfig(kind="dirichlet", value=profile_name)
    for seed in NETWORK_SEEDS:
        config = _config_with_boundaries(boundary, boundary, seed=seed)
        model = build_model(config, torch.device("cpu"))
        t = torch.linspace(0.0, 1.0, 5).reshape(-1, 1)
        expected = -1.0 + 0.25 * t
        left = torch.full_like(t, -1.0)
        right = torch.full_like(t, 1.0)
        assert torch.allclose(
            model(t, left), expected, atol=EXACTNESS_TOLERANCE, rtol=0.0
        )
        assert torch.allclose(
            model(t, right), expected, atol=EXACTNESS_TOLERANCE, rtol=0.0
        )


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
