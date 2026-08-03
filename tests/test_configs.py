from pathlib import Path

import pytest

from hcpinns.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "benchmarks"


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")))
def test_paper_configurations_validate(path: Path) -> None:
    config = load_config(path)
    assert len(config.model.hidden_layers) == 7
    assert set(config.model.hidden_layers) == {32}
    assert config.sampling.interior == 16_384
    assert config.optimizer.adam_steps == 50_000
    assert config.optimizer.lbfgs_steps == 5_000


def test_paper_domains_and_parameters() -> None:
    ac = load_config(CONFIG_DIR / "ac_case1.yaml")
    ks = load_config(CONFIG_DIR / "kuramoto_sivashinsky.yaml")
    gs = load_config(CONFIG_DIR / "gray_scott.yaml")
    advection = load_config(CONFIG_DIR / "linear_advection.yaml")
    assert ac.parameters["gamma1"] == pytest.approx(1e-3)
    assert ks.domain.t_max == pytest.approx(10.0)
    assert gs.domain.t_max == pytest.approx(20.0)
    assert advection.domain.t_max == pytest.approx(1.0)
    assert advection.sweep["c"] == (30.0, 40.0, 50.0, 60.0)


def test_explicit_boundary_constraints_override_legacy_defaults() -> None:
    config = load_config(ROOT / "configs" / "supplementary" / "ac_dirichlet.yaml")
    constraints = config.resolved_constraints
    assert constraints.x.type == "separated"
    assert constraints.x.lower
    assert constraints.x.lower[0].kind == "dirichlet"
    assert not config.method.hard_periodic
    assert config.method.hard_dirichlet
