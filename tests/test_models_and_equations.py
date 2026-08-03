from pathlib import Path

import pytest
import torch

from hcpinns.config import load_config
from hcpinns.equations import initial_condition, physical_dimension, residuals
from hcpinns.models import build_model

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "benchmarks"
BZ_CONFIG = ROOT / "configs" / "extensions" / "belousov_zhabotinsky.yaml"


@pytest.mark.parametrize("path", [*sorted(CONFIG_DIR.glob("*.yaml")), BZ_CONFIG])
def test_hard_initial_condition_is_exact(path: Path) -> None:
    config = load_config(path)
    model = build_model(config, torch.device("cpu"))
    x = torch.linspace(config.domain.x_min, config.domain.x_max, 9).reshape(-1, 1)
    t = torch.zeros_like(x) + config.domain.t_min
    physical = model(t, x)[:, : physical_dimension(config.equation)]
    assert torch.allclose(physical, initial_condition(config, x), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("path", [*sorted(CONFIG_DIR.glob("*.yaml")), BZ_CONFIG])
def test_periodic_architecture_matches_at_boundaries(path: Path) -> None:
    config = load_config(path)
    model = build_model(config, torch.device("cpu"))
    t = torch.linspace(config.domain.t_min, config.domain.t_max, 5).reshape(-1, 1)
    left = torch.full_like(t, config.domain.x_min)
    right = torch.full_like(t, config.domain.x_max)
    assert torch.allclose(model(t, left), model(t, right), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("path", [*sorted(CONFIG_DIR.glob("*.yaml")), BZ_CONFIG])
def test_residual_shape_and_backward(path: Path) -> None:
    config = load_config(path)
    model = build_model(config, torch.device("cpu"))
    t = torch.linspace(config.domain.t_min + 0.1, config.domain.t_max, 3).reshape(-1, 1)
    x = torch.linspace(config.domain.x_min + 0.1, config.domain.x_max - 0.1, 3).reshape(-1, 1)
    t.requires_grad_(True)
    x.requires_grad_(True)
    value = residuals(config, model, t, x)
    assert value.shape[0] == 3
    assert torch.isfinite(value).all()
    value.square().mean().backward()


def test_dirichlet_lift_is_exact() -> None:
    config = load_config(ROOT / "configs" / "supplementary" / "ac_dirichlet.yaml")
    model = build_model(config, torch.device("cpu"))
    t = torch.linspace(0.0, 1.0, 7).reshape(-1, 1)
    left = torch.full_like(t, -1.0)
    right = torch.full_like(t, 1.0)
    expected = torch.full_like(t, -1.0)
    assert torch.allclose(model(t, left), expected, atol=1e-6)
    assert torch.allclose(model(t, right), expected, atol=1e-6)

    x = torch.linspace(-0.8, 0.8, 7).reshape(-1, 1)
    raw = model.mlp(model.features(t, x))
    decay = torch.exp(-t)
    old_paper_lift = (
        initial_condition(config, x) * decay
        - (1.0 - decay)
        + t * (1.0 - x.square()) * raw
    )
    assert torch.allclose(model(t, x), old_paper_lift, atol=1e-6)


def test_nls_initial_condition_matches_paper_formula() -> None:
    config = load_config(CONFIG_DIR / "nonlinear_schrodinger.yaml")
    x = torch.zeros((1, 1))
    expected = 2.0 / (2.0 - 2.0**0.5) - 1.0
    assert initial_condition(config, x)[0, 0].item() == pytest.approx(expected)


def test_2d_allen_cahn_constraints_and_residual() -> None:
    config = load_config(ROOT / "configs" / "supplementary" / "ac_2d.yaml")
    model = build_model(config, torch.device("cpu"))
    t = torch.linspace(0.0, 1.0, 3).reshape(-1, 1).requires_grad_(True)
    x = torch.linspace(-0.7, 0.7, 3).reshape(-1, 1).requires_grad_(True)
    y = torch.linspace(-0.6, 0.6, 3).reshape(-1, 1).requires_grad_(True)
    initial_t = torch.zeros_like(t)
    assert torch.allclose(model(initial_t, x, y), initial_condition(config, x, y), atol=1e-6)
    left, right = torch.full_like(x, -1.0), torch.full_like(x, 1.0)
    bottom, top = torch.full_like(y, -1.0), torch.full_like(y, 1.0)
    assert torch.allclose(model(t, left, y), model(t, right, y), atol=2e-5, rtol=2e-5)
    assert torch.allclose(model(t, x, bottom), model(t, x, top), atol=2e-5, rtol=2e-5)
    value = residuals(config, model, t, x, y)
    assert value.shape == (3, 1)
    value.square().mean().backward()
