from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

from .config import ExperimentConfig


@dataclass(frozen=True)
class TrainingPoints:
    interior: np.ndarray
    initial: np.ndarray
    boundary_left: np.ndarray
    boundary_right: np.ndarray
    boundary_bottom: np.ndarray | None = None
    boundary_top: np.ndarray | None = None


def sample_training_points(
    config: ExperimentConfig,
    *,
    interior_count: int | None = None,
) -> TrainingPoints:
    domain = config.domain
    count = interior_count or config.sampling.interior
    dimensions = 3 if domain.is_2d else 2
    sampler = qmc.LatinHypercube(d=dimensions, seed=config.seed)
    unit = sampler.random(count)
    lower = [domain.t_min, domain.x_min]
    upper = [domain.t_max, domain.x_max]
    if domain.is_2d:
        assert domain.y_min is not None and domain.y_max is not None
        lower.append(domain.y_min)
        upper.append(domain.y_max)
    interior = qmc.scale(unit, lower, upper)

    rng = np.random.default_rng(config.seed)
    x_initial = rng.uniform(domain.x_min, domain.x_max, config.sampling.initial)
    if domain.is_2d:
        assert domain.y_min is not None and domain.y_max is not None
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
        return TrainingPoints(
            interior,
            initial,
            boundary_left,
            boundary_right,
            boundary_bottom,
            boundary_top,
        )
    boundary_left = np.column_stack((t_boundary, np.full_like(t_boundary, domain.x_min)))
    boundary_right = np.column_stack((t_boundary, np.full_like(t_boundary, domain.x_max)))
    return TrainingPoints(interior, initial, boundary_left, boundary_right)
