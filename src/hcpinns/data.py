from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .config import ExperimentConfig
from .equations import physical_dimension


@dataclass(frozen=True)
class ReferenceSolution:
    x: np.ndarray
    t: np.ndarray
    values: np.ndarray
    source: Path
    verified: bool


def _resolve_reference_path(config: ExperimentConfig, root: Path) -> Path:
    if config.reference is None:
        raise ValueError(f"{config.name} has no reference-data configuration")
    canonical = root / config.reference.path
    if canonical.exists():
        return canonical
    raise FileNotFoundError(
        f"No reference data for {config.name}; generate it with the MATLAB code: {canonical}"
    )


def _orient(solution: np.ndarray, nx: int, nt: int, key: str) -> np.ndarray:
    squeezed = np.asarray(solution).squeeze()
    if squeezed.shape[:2] == (nx, nt):
        return squeezed
    if squeezed.shape[:2] == (nt, nx):
        return np.swapaxes(squeezed, 0, 1)
    raise ValueError(
        f"{key}: expected ({nx}, {nt}) or ({nt}, {nx}), got {squeezed.shape}"
    )


def load_reference(config: ExperimentConfig, root: str | Path) -> ReferenceSolution:
    root_path = Path(root).resolve()
    source = _resolve_reference_path(config, root_path)
    raw = loadmat(source, simplify_cells=True)
    assert config.reference is not None
    try:
        x = np.asarray(raw[config.reference.x_key]).squeeze().astype(float)
        t = np.asarray(raw[config.reference.t_key]).squeeze().astype(float)
    except KeyError as error:
        raise KeyError(f"{source}: missing coordinate {error.args[0]!r}") from error

    components: list[np.ndarray] = []
    solution_keys = config.reference.solution_keys
    for key in solution_keys:
        if key not in raw:
            raise KeyError(f"{source}: missing solution variable {key!r}")
        value = _orient(raw[key], len(x), len(t), key)
        if np.iscomplexobj(value):
            components.extend((value.real, value.imag))
        elif value.ndim == 3:
            components.extend(value[..., index] for index in range(value.shape[-1]))
        else:
            components.append(value.astype(float))
    values = np.stack(components, axis=-1)
    expected_components = physical_dimension(config.equation)
    if values.shape[-1] != expected_components:
        raise ValueError(
            f"{source}: found {values.shape[-1]} solution component(s); "
            f"{config.equation} requires {expected_components}"
        )

    tolerance = 1e-9
    expected = config.domain
    actual_bounds = (float(t.min()), float(t.max()), float(x.min()), float(x.max()))
    expected_bounds = (
        expected.t_min,
        expected.t_max,
        expected.x_min,
        expected.x_max,
    )
    if not np.allclose(actual_bounds, expected_bounds, atol=tolerance, rtol=0.0):
        raise ValueError(
            f"{source}: bounds {actual_bounds} disagree with paper {expected_bounds}"
        )

    verified = config.reference.status == "verified"
    if verified:
        metadata = raw.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"{source}: verified reference data require a metadata struct")
        if metadata.get("equation") != config.equation:
            raise ValueError(
                f"{source}: metadata equation {metadata.get('equation')!r} "
                f"!= {config.equation!r}"
            )
        if str(metadata.get("paper_section")) != config.paper_section:
            raise ValueError(
                f"{source}: metadata paper section {metadata.get('paper_section')!r} "
                f"!= {config.paper_section!r}"
            )
        for key, expected_value in config.parameters.items():
            if key == "case":
                continue
            if key not in metadata or not np.isclose(
                float(metadata[key]), expected_value, rtol=0.0, atol=1e-12
            ):
                raise ValueError(
                    f"{source}: metadata parameter {key!r} does not match "
                    f"paper value {expected_value}"
                )
    return ReferenceSolution(x=x, t=t, values=values, source=source, verified=verified)


def relative_errors(prediction: np.ndarray, exact: np.ndarray) -> dict[str, float]:
    prediction_array = np.asarray(prediction)
    exact_array = np.asarray(exact)
    if prediction_array.shape != exact_array.shape:
        raise ValueError(
            f"Prediction shape {prediction_array.shape} != exact shape {exact_array.shape}"
        )
    difference = prediction_array - exact_array
    return {
        "relative_l1": float(np.sum(np.abs(difference)) / np.sum(np.abs(exact_array))),
        "relative_l2": float(
            np.linalg.norm(difference.ravel()) / np.linalg.norm(exact_array.ravel())
        ),
        "relative_linf": float(np.max(np.abs(difference)) / np.max(np.abs(exact_array))),
    }


def analytic_reference(config: ExperimentConfig) -> ReferenceSolution | None:
    if config.equation != "linear_advection":
        return None
    x = np.linspace(config.domain.x_min, config.domain.x_max, 501)
    t = np.linspace(config.domain.t_min, config.domain.t_max, 101)
    time_grid, space_grid = np.meshgrid(t, x)
    solution = np.sin(space_grid - config.parameters["c"] * time_grid)
    return ReferenceSolution(
        x=x,
        t=t,
        values=solution[..., None],
        source=Path("analytic:linear_advection"),
        verified=True,
    )
