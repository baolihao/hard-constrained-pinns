from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DomainConfig:
    t_min: float
    t_max: float
    x_min: float
    x_max: float
    y_min: float | None = None
    y_max: float | None = None

    @property
    def duration(self) -> float:
        return self.t_max - self.t_min

    @property
    def period(self) -> float:
        return self.x_max - self.x_min

    @property
    def is_2d(self) -> bool:
        return self.y_min is not None and self.y_max is not None

    @property
    def y_period(self) -> float:
        if self.y_min is None or self.y_max is None:
            raise ValueError("This experiment has no y domain")
        return self.y_max - self.y_min


@dataclass(frozen=True)
class ModelConfig:
    hidden_layers: tuple[int, ...] = (32,) * 7
    fourier_modes: int = 16
    output_dim: int = 1
    activation: str = "tanh"


@dataclass(frozen=True)
class MethodConfig:
    hard_periodic: bool = True
    hard_dirichlet: bool = False
    dirichlet_value: float = -1.0
    hard_initial: bool = True
    decay_rate: float = 1.0
    self_adaptive: bool = True
    mini_batch: bool = False
    batch_size: int = 3280
    baseline: str = "hcpinn"
    causal_chunks: int = 32
    causal_epsilon: float = 1.0
    rba_decay: float = 0.999
    rba_eta: float = 0.01


@dataclass(frozen=True)
class SamplingConfig:
    interior: int = 16384
    initial: int = 128
    boundary: int = 128


@dataclass(frozen=True)
class OptimizerConfig:
    adam_steps: int = 50_000
    adam_lr: float = 1e-3
    adaptive_lr: float = 5e-3
    lbfgs_steps: int = 5_000
    lbfgs_lr: float = 1.0


@dataclass(frozen=True)
class ReferenceConfig:
    path: str
    status: str = "verified"
    x_key: str = "x"
    t_key: str = "t"
    solution_keys: tuple[str, ...] = ("solution",)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    equation: str
    paper_section: str
    domain: DomainConfig
    parameters: dict[str, float]
    model: ModelConfig = field(default_factory=ModelConfig)
    method: MethodConfig = field(default_factory=MethodConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    reference: ReferenceConfig | None = None
    seed: int = 1234
    repetitions: int = 1
    sweep: dict[str, tuple[float, ...]] = field(default_factory=dict)

    def validate(self) -> None:
        if self.domain.duration <= 0 or self.domain.period <= 0:
            raise ValueError(f"{self.name}: domain bounds must be increasing")
        if (self.domain.y_min is None) != (self.domain.y_max is None):
            raise ValueError(f"{self.name}: y_min and y_max must be specified together")
        if self.domain.is_2d and self.domain.y_period <= 0:
            raise ValueError(f"{self.name}: y domain bounds must be increasing")
        if len(self.model.hidden_layers) != 7:
            raise ValueError(
                f"{self.name}: the paper specifies exactly seven hidden layers"
            )
        if any(width != 32 for width in self.model.hidden_layers):
            raise ValueError(
                f"{self.name}: the paper specifies 32 neurons in every hidden layer"
            )
        expected_sampling = (
            (10_000, 4_096, 800) if self.domain.is_2d else (16_384, 128, 128)
        )
        if self.sampling.interior != expected_sampling[0]:
            raise ValueError(
                f"{self.name}: the paper specifies {expected_sampling[0]:,} interior points"
            )
        if (self.sampling.initial, self.sampling.boundary) != expected_sampling[1:]:
            raise ValueError(
                f"{self.name}: unexpected initial/boundary sampling budget"
            )
        if self.optimizer.adam_steps != 50_000:
            raise ValueError(f"{self.name}: the paper specifies 50,000 Adam steps")
        if self.optimizer.lbfgs_steps != 5_000:
            raise ValueError(f"{self.name}: the paper specifies 5,000 L-BFGS steps")
        if self.method.hard_initial and self.method.decay_rate not in (0.1, 1.0):
            raise ValueError(f"{self.name}: IC1/IC2 require decay rate 1 or 0.1")
        if self.method.hard_periodic and self.method.hard_dirichlet:
            raise ValueError(f"{self.name}: periodic and Dirichlet hard constraints conflict")
        if self.method.baseline not in {"hcpinn", "causal", "rba"}:
            raise ValueError(f"{self.name}: baseline must be hcpinn, causal, or rba")
        if self.method.baseline != "hcpinn" and self.method.self_adaptive:
            raise ValueError(f"{self.name}: comparison baselines cannot also use SA weights")
        if self.method.causal_chunks < 1 or self.method.causal_epsilon <= 0:
            raise ValueError(f"{self.name}: invalid causal weighting parameters")
        if not 0 <= self.method.rba_decay < 1 or self.method.rba_eta <= 0:
            raise ValueError(f"{self.name}: invalid RBA weighting parameters")
        if self.model.activation != "tanh":
            raise ValueError(f"{self.name}: the paper specifies tanh activations")
        if self.reference and self.reference.status not in {"unverified", "verified"}:
            raise ValueError(
                f"{self.name}: reference status must be 'unverified' or 'verified'"
            )


def _tuple_values(data: dict[str, Any], key: str) -> dict[str, Any]:
    converted = dict(data)
    if key in converted:
        converted[key] = tuple(converted[key])
    return converted


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path}: expected a YAML mapping")

    reference_raw = raw.get("reference")
    reference = None
    if reference_raw:
        reference_values = _tuple_values(reference_raw, "solution_keys")
        reference = ReferenceConfig(**reference_values)

    sweep = {
        key: tuple(float(value) for value in values)
        for key, values in raw.get("sweep", {}).items()
    }
    config = ExperimentConfig(
        name=raw["name"],
        equation=raw["equation"],
        paper_section=str(raw["paper_section"]),
        domain=DomainConfig(**raw["domain"]),
        parameters={key: float(value) for key, value in raw["parameters"].items()},
        model=ModelConfig(**_tuple_values(raw.get("model", {}), "hidden_layers")),
        method=MethodConfig(**raw.get("method", {})),
        sampling=SamplingConfig(**raw.get("sampling", {})),
        optimizer=OptimizerConfig(**raw.get("optimizer", {})),
        reference=reference,
        seed=int(raw.get("seed", 1234)),
        repetitions=int(raw.get("repetitions", 1)),
        sweep=sweep,
    )
    config.validate()
    return config
