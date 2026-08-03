from __future__ import annotations

from dataclasses import replace
from itertools import product

from .config import ExperimentConfig


def ablation_configs(config: ExperimentConfig) -> list[ExperimentConfig]:
    """Return the paper's PBC x IC x SA grid without copying training code."""
    mini_batch_values = (False, True) if config.method.mini_batch else (False,)
    variants: list[ExperimentConfig] = []
    for periodic, decay, adaptive, mini_batch in product(
        (False, True), (None, 1.0, 0.1), (False, True), mini_batch_values
    ):
        ic_label = "soft_ic" if decay is None else ("ic1" if decay == 1.0 else "ic2")
        method = replace(
            config.method,
            hard_periodic=periodic,
            hard_dirichlet=False,
            hard_initial=decay is not None,
            decay_rate=config.method.decay_rate if decay is None else decay,
            self_adaptive=adaptive,
            mini_batch=mini_batch,
            baseline="hcpinn",
        )
        labels = ["pbc" if periodic else "soft_pbc", ic_label, "sa" if adaptive else "plain"]
        if config.method.mini_batch:
            labels.append("minibatch" if mini_batch else "fullbatch")
        variants.append(
            replace(
                config,
                name=f"{config.name}__{'__'.join(labels)}",
                method=method,
                constraints=None,
            )
        )
    return variants


def sweep_configs(config: ExperimentConfig) -> list[ExperimentConfig]:
    """Expand configured parameter sweeps and independent repetitions."""
    if not config.sweep:
        raise ValueError(f"{config.name} has no sweep values")
    keys = sorted(config.sweep)
    variants: list[ExperimentConfig] = []
    for values in product(*(config.sweep[key] for key in keys)):
        parameters = dict(config.parameters)
        parameters.update(dict(zip(keys, values, strict=True)))
        value_label = "__".join(
            f"{key}{value:g}" for key, value in zip(keys, values, strict=True)
        )
        for repetition in range(config.repetitions):
            variants.append(
                replace(
                    config,
                    name=f"{config.name}__{value_label}__rep{repetition + 1:02d}",
                    parameters=parameters,
                    seed=config.seed + repetition,
                    repetitions=1,
                    sweep={},
                )
            )
    return variants


def sensitivity_configs(
    config: ExperimentConfig, modes: tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32)
) -> list[ExperimentConfig]:
    return [
        replace(
            config,
            name=f"{config.name}__fourier_m{mode}",
            model=replace(config.model, fourier_modes=mode),
        )
        for mode in modes
    ]


def comparison_configs(config: ExperimentConfig) -> list[ExperimentConfig]:
    """Build HCPINN, Causal PINN, and enhanced-RBA comparison runs."""
    variants = []
    for baseline in ("hcpinn", "causal", "rba"):
        method = replace(
            config.method,
            baseline=baseline,
            self_adaptive=config.method.self_adaptive if baseline == "hcpinn" else False,
        )
        variants.append(replace(config, name=f"{config.name}__{baseline}", method=method))
    return variants
