from pathlib import Path

from hcpinns.config import load_config
from hcpinns.experiments import (
    ablation_configs,
    comparison_configs,
    sensitivity_configs,
    sweep_configs,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs" / "benchmarks"


def test_ablation_grid_is_config_driven() -> None:
    ac = load_config(CONFIGS / "ac_case1.yaml")
    gray_scott = load_config(CONFIGS / "gray_scott.yaml")
    assert len(ablation_configs(ac)) == 12
    assert len(ablation_configs(gray_scott)) == 24


def test_advection_sweep_has_four_speeds_and_ten_repetitions() -> None:
    config = load_config(CONFIGS / "linear_advection.yaml")
    variants = sweep_configs(config)
    assert len(variants) == 40
    assert {variant.parameters["c"] for variant in variants} == {30.0, 40.0, 50.0, 60.0}
    assert len({variant.name for variant in variants}) == 40


def test_sensitivity_and_comparison_variants() -> None:
    config = load_config(CONFIGS / "ac_case1.yaml")
    modes = [variant.model.fourier_modes for variant in sensitivity_configs(config, (4, 8))]
    assert modes == [4, 8]
    comparisons = comparison_configs(config)
    assert [variant.method.baseline for variant in comparisons] == ["hcpinn", "causal", "rba"]
    assert not comparisons[1].method.self_adaptive
