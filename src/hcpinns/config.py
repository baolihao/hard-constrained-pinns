from __future__ import annotations

from dataclasses import dataclass, field, replace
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
class InitialConstraintConfig:
    enforcement: str = "hard"


@dataclass(frozen=True)
class BoundaryConditionConfig:
    kind: str
    enforcement: str = "hard"
    value: float | str = 0.0
    alpha: float | None = None
    beta: float | None = None
    components: tuple[int, ...] | None = None
    operator: str | None = None


@dataclass(frozen=True)
class AxisConstraintConfig:
    type: str = "periodic"
    enforcement: str = "hard"
    lower: tuple[BoundaryConditionConfig, ...] = ()
    upper: tuple[BoundaryConditionConfig, ...] = ()


@dataclass(frozen=True)
class ConstraintConfig:
    initial: InitialConstraintConfig = field(default_factory=InitialConstraintConfig)
    x: AxisConstraintConfig = field(default_factory=AxisConstraintConfig)
    y: AxisConstraintConfig | None = None
    surface: tuple[BoundaryConditionConfig, ...] = ()


@dataclass(frozen=True)
class GeometryConfig:
    kind: str
    center_x: float = 0.0
    center_y: float = 0.0
    radius: float | None = None
    radius_x: float | None = None
    radius_y: float | None = None
    profile: str | None = None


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
    constraints: ConstraintConfig | None = None
    geometry: GeometryConfig | None = None
    seed: int = 1234
    repetitions: int = 1
    sweep: dict[str, tuple[float, ...]] = field(default_factory=dict)

    @property
    def resolved_constraints(self) -> ConstraintConfig:
        """Return explicit constraints or translate the legacy method flags."""
        if self.constraints is not None:
            return self.constraints
        initial = InitialConstraintConfig(
            enforcement="hard" if self.method.hard_initial else "soft"
        )
        if self.method.hard_periodic:
            x_constraint = AxisConstraintConfig(type="periodic", enforcement="hard")
        elif self.method.hard_dirichlet:
            boundary = BoundaryConditionConfig(
                kind="dirichlet",
                enforcement="hard",
                value=self.method.dirichlet_value,
            )
            x_constraint = AxisConstraintConfig(
                type="separated",
                lower=(boundary,),
                upper=(boundary,),
            )
        else:
            x_constraint = AxisConstraintConfig(type="periodic", enforcement="soft")
        return ConstraintConfig(
            initial=initial,
            x=x_constraint,
            y=x_constraint if self.domain.is_2d else None,
        )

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
        constraints = self.resolved_constraints
        if constraints.initial.enforcement not in {"hard", "soft"}:
            raise ValueError(f"{self.name}: initial enforcement must be hard or soft")
        if self.domain.is_2d and constraints.y is None:
            raise ValueError(f"{self.name}: 2D constraints require a y axis specification")
        if not self.domain.is_2d and constraints.y is not None:
            raise ValueError(f"{self.name}: 1D constraints cannot specify a y axis")
        if self.geometry is not None:
            if not self.domain.is_2d:
                raise ValueError(f"{self.name}: implicit geometries require a 2D domain")
            if self.geometry.kind not in {"circle", "ellipse", "custom"}:
                raise ValueError(f"{self.name}: unsupported implicit geometry kind")
            if self.geometry.kind == "circle":
                if self.geometry.radius is None or self.geometry.radius <= 0:
                    raise ValueError(f"{self.name}: a circle requires a positive radius")
                if not (
                    self.domain.x_min <= self.geometry.center_x - self.geometry.radius
                    and self.geometry.center_x + self.geometry.radius <= self.domain.x_max
                    and self.domain.y_min <= self.geometry.center_y - self.geometry.radius
                    and self.geometry.center_y + self.geometry.radius <= self.domain.y_max
                ):
                    raise ValueError(f"{self.name}: circle must fit inside domain bounds")
            elif self.geometry.kind == "ellipse":
                if (
                    self.geometry.radius_x is None
                    or self.geometry.radius_x <= 0
                    or self.geometry.radius_y is None
                    or self.geometry.radius_y <= 0
                ):
                    raise ValueError(
                        f"{self.name}: an ellipse requires positive radius_x/radius_y"
                    )
                if not (
                    self.domain.x_min <= self.geometry.center_x - self.geometry.radius_x
                    and self.geometry.center_x + self.geometry.radius_x <= self.domain.x_max
                    and self.domain.y_min <= self.geometry.center_y - self.geometry.radius_y
                    and self.geometry.center_y + self.geometry.radius_y <= self.domain.y_max
                ):
                    raise ValueError(f"{self.name}: ellipse must fit inside domain bounds")
            elif not self.geometry.profile:
                raise ValueError(f"{self.name}: custom geometry requires a profile")
            if (
                constraints.x.type != "none"
                or constraints.y is None
                or constraints.y.type != "none"
            ):
                raise ValueError(
                    f"{self.name}: implicit geometry uses x/y type 'none' and surface BCs"
                )
            if not constraints.surface:
                raise ValueError(f"{self.name}: implicit geometry requires surface constraints")
        elif constraints.surface:
            raise ValueError(f"{self.name}: surface constraints require an implicit geometry")
        axes = [("x", constraints.x)]
        if constraints.y is not None:
            axes.append(("y", constraints.y))
        for axis_name, axis in axes:
            if axis.type not in {"none", "periodic", "separated"}:
                raise ValueError(
                    f"{self.name}: {axis_name} constraint type must be none, periodic, or separated"
                )
            if axis.type == "none":
                if axis.lower or axis.upper:
                    raise ValueError(f"{self.name}: none constraints do not take lower/upper")
                continue
            if axis.type == "periodic":
                if axis.enforcement not in {"hard", "soft"}:
                    raise ValueError(
                        f"{self.name}: {axis_name} periodic enforcement must be hard or soft"
                    )
                if axis.lower or axis.upper:
                    raise ValueError(
                        f"{self.name}: periodic constraints do not take lower/upper"
                    )
                continue
            if not axis.lower or not axis.upper:
                raise ValueError(
                    f"{self.name}: separated {axis_name} constraints require lower and upper"
                )
            for side, boundaries in (("lower", axis.lower), ("upper", axis.upper)):
                claimed_components: set[int] = set()
                wildcard = len(boundaries) == 1 and boundaries[0].components is None
                if any(boundary.components is None for boundary in boundaries) and not wildcard:
                    raise ValueError(
                        f"{self.name}: wildcard and component-specific {axis_name} "
                        f"{side} constraints cannot be mixed"
                    )
                for boundary in boundaries:
                    if boundary.kind not in {
                        "dirichlet",
                        "neumann",
                        "robin",
                        "nonlinear",
                    }:
                        raise ValueError(
                            f"{self.name}: unsupported {axis_name} {side} boundary kind"
                        )
                    if boundary.enforcement not in {"hard", "soft"}:
                        raise ValueError(
                            f"{self.name}: {axis_name} {side} enforcement must be hard or soft"
                        )
                    if boundary.components is not None:
                        components = set(boundary.components)
                        if not components or min(components) < 0:
                            raise ValueError(
                                f"{self.name}: invalid {axis_name} {side} components"
                            )
                        if max(components) >= self.model.output_dim:
                            raise ValueError(
                                f"{self.name}: boundary component exceeds model output_dim"
                            )
                        if claimed_components & components:
                            raise ValueError(
                                f"{self.name}: duplicate {axis_name} {side} component"
                            )
                        claimed_components.update(components)
                    if boundary.kind == "nonlinear":
                        if boundary.enforcement != "soft":
                            raise ValueError(
                                f"{self.name}: nonlinear boundary operators require "
                                "soft enforcement"
                            )
                        if not boundary.operator:
                            raise ValueError(
                                f"{self.name}: nonlinear boundary requires a "
                                "registered operator"
                            )
                    elif boundary.kind == "robin":
                        if boundary.alpha is None or boundary.beta is None:
                            raise ValueError(
                                f"{self.name}: Robin boundaries require alpha and beta"
                            )
                        if boundary.alpha == 0 and boundary.beta == 0:
                            raise ValueError(
                                f"{self.name}: Robin alpha and beta cannot both be zero"
                            )
        claimed_surface_components: set[int] = set()
        surface_wildcard = (
            len(constraints.surface) == 1
            and constraints.surface[0].components is None
        )
        if (
            any(boundary.components is None for boundary in constraints.surface)
            and not surface_wildcard
        ):
            raise ValueError(
                f"{self.name}: wildcard and component-specific surface constraints cannot mix"
            )
        for boundary in constraints.surface:
            if boundary.kind not in {"dirichlet", "neumann", "robin", "nonlinear"}:
                raise ValueError(f"{self.name}: unsupported surface boundary kind")
            if boundary.enforcement not in {"hard", "soft"}:
                raise ValueError(f"{self.name}: surface enforcement must be hard or soft")
            if boundary.components is not None:
                components = set(boundary.components)
                if (
                    not components
                    or min(components) < 0
                    or max(components) >= self.model.output_dim
                ):
                    raise ValueError(f"{self.name}: invalid surface components")
                if claimed_surface_components & components:
                    raise ValueError(f"{self.name}: duplicate surface component")
                claimed_surface_components.update(components)
            if boundary.kind == "nonlinear":
                if boundary.enforcement != "soft":
                    raise ValueError(
                        f"{self.name}: nonlinear boundary operators require soft enforcement"
                    )
                if not boundary.operator:
                    raise ValueError(
                        f"{self.name}: nonlinear boundary requires a registered operator"
                    )
            elif boundary.enforcement == "hard" and boundary.kind != "dirichlet":
                raise ValueError(
                    f"{self.name}: curved hard constraints currently support Dirichlet only"
                )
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


def _boundary_conditions(raw: Any) -> tuple[BoundaryConditionConfig, ...]:
    if raw is None:
        return ()
    values = raw if isinstance(raw, list) else [raw]
    conditions = []
    for value in values:
        converted = _tuple_values(value, "components")
        conditions.append(BoundaryConditionConfig(**converted))
    return tuple(conditions)


def _axis_constraint(raw: dict[str, Any] | None) -> AxisConstraintConfig:
    values = raw or {}
    return AxisConstraintConfig(
        type=values.get("type", "periodic"),
        enforcement=values.get("enforcement", "hard"),
        lower=_boundary_conditions(values.get("lower")),
        upper=_boundary_conditions(values.get("upper")),
    )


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
    constraints_raw = raw.get("constraints")
    constraints = None
    if constraints_raw is not None:
        initial_constraint = InitialConstraintConfig(
            **constraints_raw.get("initial", {})
        )
        x_constraint = _axis_constraint(constraints_raw.get("x"))
        y_raw = constraints_raw.get("y")
        y_constraint = _axis_constraint(y_raw) if y_raw is not None else None
        constraints = ConstraintConfig(
            initial=initial_constraint,
            x=x_constraint,
            y=y_constraint,
            surface=_boundary_conditions(constraints_raw.get("surface")),
        )
    geometry_raw = raw.get("geometry")
    geometry = GeometryConfig(**geometry_raw) if geometry_raw is not None else None
    method = MethodConfig(**raw.get("method", {}))
    if constraints is not None:
        axis = constraints.x
        hard_dirichlet = (
            constraints.y is None
            and axis.type == "separated"
            and len(axis.lower) == len(axis.upper) == 1
            and axis.lower[0].kind == axis.upper[0].kind == "dirichlet"
            and axis.lower[0].enforcement == axis.upper[0].enforcement == "hard"
        )
        spatial_axes = (axis,) if constraints.y is None else (axis, constraints.y)
        method = replace(
            method,
            hard_periodic=all(
                item.type == "periodic" and item.enforcement == "hard"
                for item in spatial_axes
            ),
            hard_dirichlet=hard_dirichlet,
            hard_initial=constraints.initial.enforcement == "hard",
        )
    config = ExperimentConfig(
        name=raw["name"],
        equation=raw["equation"],
        paper_section=str(raw["paper_section"]),
        domain=DomainConfig(**raw["domain"]),
        parameters={key: float(value) for key, value in raw["parameters"].items()},
        model=ModelConfig(**_tuple_values(raw.get("model", {}), "hidden_layers")),
        method=method,
        sampling=SamplingConfig(**raw.get("sampling", {})),
        optimizer=OptimizerConfig(**raw.get("optimizer", {})),
        reference=reference,
        constraints=constraints,
        geometry=geometry,
        seed=int(raw.get("seed", 1234)),
        repetitions=int(raw.get("repetitions", 1)),
        sweep=sweep,
    )
    config.validate()
    return config
