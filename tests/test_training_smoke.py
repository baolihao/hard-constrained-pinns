from dataclasses import replace
from pathlib import Path

import pytest
import torch

from hcpinns.config import load_config
from hcpinns.training import RuntimeOptions, Trainer, save_result

ROOT = Path(__file__).resolve().parents[1]


def test_tiny_adam_training_step() -> None:
    config = load_config(ROOT / "configs" / "benchmarks" / "ac_case1.yaml")
    trainer = Trainer(
        config,
        torch.device("cpu"),
        RuntimeOptions(adam_steps=1, lbfgs_steps=0, interior_points=8, log_every=1),
    )
    result = trainer.train()
    assert len(result.history) == 1
    assert result.history[0]["loss"] >= 0.0


@pytest.mark.parametrize("baseline", ["causal", "rba"])
def test_comparison_baseline_training_step(baseline: str) -> None:
    config = load_config(ROOT / "configs" / "benchmarks" / "ac_case1.yaml")
    config = replace(
        config,
        method=replace(config.method, baseline=baseline, self_adaptive=False),
    )
    trainer = Trainer(
        config,
        torch.device("cpu"),
        RuntimeOptions(adam_steps=1, lbfgs_steps=0, interior_points=8, log_every=1),
    )
    assert trainer.train().history[0]["loss"] >= 0.0


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    config = load_config(ROOT / "configs" / "benchmarks" / "ac_case1.yaml")
    options = RuntimeOptions(adam_steps=1, lbfgs_steps=0, interior_points=8, log_every=1)
    result = Trainer(config, torch.device("cpu"), options).train()
    save_result(tmp_path, config, result)
    restored = Trainer(config, torch.device("cpu"), options)
    restored.load_checkpoint(tmp_path / "model.pt")
    for expected, actual in zip(
        result.model.parameters(), restored.model.parameters(), strict=True
    ):
        assert torch.equal(expected, actual)
