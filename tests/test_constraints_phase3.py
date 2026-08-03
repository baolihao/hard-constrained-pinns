import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from hcpinns.config import (
    AxisConstraintConfig,
    BoundaryConditionConfig,
    GeometryConfig,
    InitialConstraintConfig,
    SamplingConfig,
    load_config,
)
from hcpinns.constraints import boundary_target, register_boundary_profile
from hcpinns.equations import initial_condition, residuals
from hcpinns.geometry import (
    geometry_distance,
    r_difference,
    r_intersection,
    r_union,
    register_implicit_geometry,
)
from hcpinns.models import build_model
from hcpinns.sampling import sample_training_points
from hcpinns.training import RuntimeOptions, Trainer, predict_2d_grid

ROOT = Path(__file__).resolve().parents[1]
CIRCLE_CONFIG = ROOT / "configs" / "supplementary" / "ac_2d_circle.yaml"


def test_circle_sampling_stays_inside_and_on_the_geometry() -> None:
    config = load_config(CIRCLE_CONFIG)
    points = sample_training_points(config, interior_count=64)
    interior_x = torch.tensor(points.interior[:, 1:2], dtype=torch.float64)
    interior_y = torch.tensor(points.interior[:, 2:3], dtype=torch.float64)
    assert torch.all(geometry_distance(config, interior_x, interior_y) >= 0.0)
    assert points.boundary_geometry is not None
    boundary_x = torch.tensor(points.boundary_geometry[:, 1:2], dtype=torch.float64)
    boundary_y = torch.tensor(points.boundary_geometry[:, 2:3], dtype=torch.float64)
    assert torch.allclose(
        geometry_distance(config, boundary_x, boundary_y),
        torch.zeros_like(boundary_x),
        atol=1e-12,
    )


def test_ellipse_boundary_sampler_matches_implicit_function() -> None:
    config = load_config(CIRCLE_CONFIG)
    config = replace(
        config,
        name="ellipse_geometry",
        geometry=GeometryConfig(
            kind="ellipse",
            center_x=0.0,
            center_y=0.0,
            radius_x=0.8,
            radius_y=0.5,
        ),
    )
    config.validate()
    points = sample_training_points(config, interior_count=16)
    assert points.boundary_geometry is not None
    x = torch.tensor(points.boundary_geometry[:, 1:2], dtype=torch.float64)
    y = torch.tensor(points.boundary_geometry[:, 2:3], dtype=torch.float64)
    assert torch.allclose(
        geometry_distance(config, x, y),
        torch.zeros_like(x),
        atol=1e-12,
    )


def test_circle_hard_dirichlet_constraint_is_exact() -> None:
    config = load_config(CIRCLE_CONFIG)
    model = build_model(config, torch.device("cpu"))
    angle = torch.linspace(0.0, 2.0 * math.pi, 9).reshape(-1, 1)
    t = torch.linspace(0.0, 1.0, 9).reshape(-1, 1)
    x = 0.9 * torch.cos(angle)
    y = 0.9 * torch.sin(angle)
    assert torch.allclose(model(t, x, y), torch.zeros_like(t), atol=2e-6)

    interior_t = torch.tensor([[0.2], [0.7]], requires_grad=True)
    interior_x = torch.tensor([[-0.3], [0.4]], requires_grad=True)
    interior_y = torch.tensor([[0.2], [-0.1]], requires_grad=True)
    value = residuals(config, model, interior_t, interior_x, interior_y)
    value.square().mean().backward()

    _, _, _, prediction = predict_2d_grid(
        config,
        model,
        torch.device("cpu"),
        times=np.array([0.5]),
        grid_size=5,
    )
    assert np.isnan(prediction[0, 0, 0])
    assert np.isfinite(prediction[0, 2, 2])


def test_curved_dirichlet_lift_preserves_a_compatible_hard_initial_condition() -> None:
    profile_name = "test_ac2d_circle_initial_trace"

    def initial_trace(config, t, x, y):
        if x is None or y is None:
            raise ValueError("The profile requires x and y")
        return torch.sin(4.0 * math.pi * x) * torch.cos(4.0 * math.pi * y)

    register_boundary_profile(profile_name, initial_trace)
    config = load_config(CIRCLE_CONFIG)
    boundary = BoundaryConditionConfig(kind="dirichlet", value=profile_name)
    constraints = replace(
        config.resolved_constraints,
        initial=InitialConstraintConfig(enforcement="hard"),
        surface=(boundary,),
    )
    config = replace(config, name="circle_hard_ic", constraints=constraints)
    model = build_model(config, torch.device("cpu"))

    x = torch.tensor([[-0.4], [0.0], [0.5]])
    y = torch.tensor([[0.2], [-0.3], [0.1]])
    t0 = torch.zeros_like(x)
    assert torch.allclose(model(t0, x, y), initial_condition(config, x, y), atol=1e-6)

    angle = torch.linspace(0.0, 2.0 * math.pi, 7).reshape(-1, 1)
    boundary_x = 0.9 * torch.cos(angle)
    boundary_y = 0.9 * torch.sin(angle)
    t = torch.linspace(0.0, 1.0, 7).reshape(-1, 1)
    expected = boundary_target(config, boundary, t, boundary_x, boundary_y)
    assert torch.allclose(model(t, boundary_x, boundary_y), expected, atol=3e-6)


def test_nonlinear_surface_operator_uses_soft_fallback() -> None:
    config = load_config(
        ROOT / "configs" / "supplementary" / "ac_2d_circle_nonlinear.yaml"
    )
    config = replace(
        config,
        sampling=SamplingConfig(interior=8, initial=8, boundary=8),
    )
    trainer = Trainer(
        config,
        torch.device("cpu"),
        RuntimeOptions(adam_steps=0, lbfgs_steps=0, interior_points=8),
    )
    loss = trainer._soft_constraint_loss()
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    loss.backward()


def test_nonlinear_operator_also_supports_rectangular_soft_boundaries() -> None:
    config = load_config(ROOT / "configs" / "benchmarks" / "ac_case1.yaml")
    nonlinear = BoundaryConditionConfig(
        kind="nonlinear",
        operator="cubic_robin",
        enforcement="soft",
        alpha=1.0,
        beta=0.1,
        value=0.0,
    )
    constraints = replace(
        config.resolved_constraints,
        x=AxisConstraintConfig(
            type="separated",
            lower=(nonlinear,),
            upper=(nonlinear,),
        ),
    )
    config = replace(
        config,
        name="ac_rectangular_nonlinear_boundary",
        constraints=constraints,
        sampling=SamplingConfig(interior=8, initial=8, boundary=8),
    )
    trainer = Trainer(
        config,
        torch.device("cpu"),
        RuntimeOptions(adam_steps=0, lbfgs_steps=0, interior_points=8),
    )
    loss = trainer._soft_constraint_loss()
    assert torch.isfinite(loss)
    loss.backward()


def test_hard_nonlinear_surface_operator_is_rejected() -> None:
    config = load_config(
        ROOT / "configs" / "supplementary" / "ac_2d_circle_nonlinear.yaml"
    )
    nonlinear = replace(config.resolved_constraints.surface[0], enforcement="hard")
    config = replace(
        config,
        constraints=replace(config.resolved_constraints, surface=(nonlinear,)),
    )
    with pytest.raises(ValueError, match="require soft enforcement"):
        config.validate()


def test_custom_geometry_registry_and_r_functions() -> None:
    geometry_name = "test_offset_circle"

    def distance(config, x, y):
        return 0.5 - torch.sqrt((x - 0.1).square() + (y + 0.2).square())

    def boundary(config, count, rng):
        angle = rng.uniform(0.0, 2.0 * np.pi, count)
        return np.column_stack((0.1 + 0.5 * np.cos(angle), -0.2 + 0.5 * np.sin(angle)))

    register_implicit_geometry(geometry_name, distance, boundary)
    config = load_config(CIRCLE_CONFIG)
    config = replace(
        config,
        name="custom_geometry",
        geometry=GeometryConfig(kind="custom", profile=geometry_name),
    )
    config.validate()
    points = sample_training_points(config, interior_count=16)
    assert points.boundary_geometry is not None

    zero = torch.zeros((1, 1))
    positive = torch.ones((1, 1))
    assert torch.equal(r_intersection(zero, positive), zero)
    assert torch.equal(r_union(zero, -positive), zero)
    assert torch.equal(r_difference(zero, -positive), zero)
