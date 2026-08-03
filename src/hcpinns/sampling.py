from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

from .config import ExperimentConfig
from .geometry import points_inside_geometry, sample_geometry_boundary


@dataclass(frozen=True)
class TrainingPoints:
    interior: np.ndarray
    initial: np.ndarray
    boundary_left: np.ndarray
    boundary_right: np.ndarray
    boundary_bottom: np.ndarray | None = None
    boundary_top: np.ndarray | None = None
    boundary_geometry: np.ndarray | None = None


def _sample_inside_geometry(
    config: ExperimentConfig,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    domain = config.domain
    if domain.y_min is None or domain.y_max is None:
        raise ValueError("Implicit geometry sampling requires a 2D domain")
    accepted: list[np.ndarray] = []
    total = 0
    for _ in range(100):
        batch_size = max(256, 2 * (count - total))
        candidates = np.column_stack(
            (
                rng.uniform(domain.x_min, domain.x_max, batch_size),
                rng.uniform(domain.y_min, domain.y_max, batch_size),
            )
        )
        inside = candidates[points_inside_geometry(config, candidates)]
        accepted.append(inside)
        total += len(inside)
        if total >= count:
            return np.concatenate(accepted, axis=0)[:count]
    raise ValueError(f"{config.name}: failed to sample enough points inside geometry")


def sample_training_points(
    config: ExperimentConfig,
    *,
    interior_count: int | None = None,
) -> TrainingPoints:
    domain = config.domain
    count = interior_count or config.sampling.interior
    dimensions = 3 if domain.is_2d else 2
    rng = np.random.default_rng(config.seed)
    if config.geometry is not None:
        interior_space = _sample_inside_geometry(config, count, rng)
        interior = np.column_stack(
            (
                rng.uniform(domain.t_min, domain.t_max, count),
                interior_space,
            )
        )
        initial_space = _sample_inside_geometry(config, config.sampling.initial, rng)
        x_initial = initial_space[:, 0]
    else:
        sampler = qmc.LatinHypercube(d=dimensions, seed=config.seed)
        unit = sampler.random(count)
        lower = [domain.t_min, domain.x_min]
        upper = [domain.t_max, domain.x_max]
        if domain.is_2d:
            assert domain.y_min is not None and domain.y_max is not None
            lower.append(domain.y_min)
            upper.append(domain.y_max)
        interior = qmc.scale(unit, lower, upper)
        x_initial = rng.uniform(domain.x_min, domain.x_max, config.sampling.initial)

    if domain.is_2d:
        assert domain.y_min is not None and domain.y_max is not None
        if config.geometry is not None:
            y_initial = initial_space[:, 1]
        else:
            y_initial = rng.uniform(domain.y_min, domain.y_max, config.sampling.initial)
        initial = np.column_stack(
            (np.full_like(x_initial, domain.t_min), x_initial, y_initial)
        )
    else:
        initial = np.column_stack((np.full_like(x_initial, domain.t_min), x_initial))

    t_boundary = rng.uniform(domain.t_min, domain.t_max, config.sampling.boundary)
    if domain.is_2d:
        assert domain.y_min is not None and domain.y_max is not None
        other_y = rng.uniform(domain.y_min, domain.y_max, config.sampling.boundary)
        boundary_left = np.column_stack(
            (t_boundary, np.full_like(t_boundary, domain.x_min), other_y)
        )
        boundary_right = np.column_stack(
            (t_boundary, np.full_like(t_boundary, domain.x_max), other_y)
        )
        other_x = rng.uniform(domain.x_min, domain.x_max, config.sampling.boundary)
        boundary_bottom = np.column_stack(
            (t_boundary, other_x, np.full_like(t_boundary, domain.y_min))
        )
        boundary_top = np.column_stack(
            (t_boundary, other_x, np.full_like(t_boundary, domain.y_max))
        )
        boundary_geometry = None
        if config.geometry is not None:
            geometry_space = sample_geometry_boundary(
                config,
                config.sampling.boundary,
                rng,
            )
            boundary_geometry = np.column_stack((t_boundary, geometry_space))
        return TrainingPoints(
            interior,
            initial,
            boundary_left,
            boundary_right,
            boundary_bottom,
            boundary_top,
            boundary_geometry,
        )
    boundary_left = np.column_stack((t_boundary, np.full_like(t_boundary, domain.x_min)))
    boundary_right = np.column_stack((t_boundary, np.full_like(t_boundary, domain.x_max)))
    return TrainingPoints(interior, initial, boundary_left, boundary_right)
