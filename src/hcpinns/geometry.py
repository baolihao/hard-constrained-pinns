from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from .config import ExperimentConfig

DistanceFunction = Callable[
    [ExperimentConfig, torch.Tensor, torch.Tensor], torch.Tensor
]
BoundarySampler = Callable[
    [ExperimentConfig, int, np.random.Generator], np.ndarray
]

_CUSTOM_GEOMETRIES: dict[str, tuple[DistanceFunction, BoundarySampler]] = {}


def register_implicit_geometry(
    name: str,
    distance: DistanceFunction,
    boundary_sampler: BoundarySampler,
) -> None:
    """Register a positive-inside implicit function and matching boundary sampler."""
    if not name or name in _CUSTOM_GEOMETRIES:
        raise ValueError(f"Implicit geometry {name!r} is empty or already registered")
    _CUSTOM_GEOMETRIES[name] = (distance, boundary_sampler)


def r_intersection(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """R-function whose positive set is the intersection of two positive sets."""
    return left + right - torch.sqrt(left.square() + right.square())


def r_union(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """R-function whose positive set is the union of two positive sets."""
    return left + right + torch.sqrt(left.square() + right.square())


def r_difference(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """R-function for the positive set of left excluding the positive set of right."""
    return r_intersection(left, -right)


def _geometry_parameters(config: ExperimentConfig) -> tuple[float, float, float, float]:
    geometry = config.geometry
    if geometry is None:
        raise ValueError("This experiment has no implicit geometry")
    center_x = geometry.center_x
    center_y = geometry.center_y
    if geometry.kind == "circle":
        assert geometry.radius is not None
        return center_x, center_y, geometry.radius, geometry.radius
    assert geometry.radius_x is not None and geometry.radius_y is not None
    return center_x, center_y, geometry.radius_x, geometry.radius_y


def geometry_distance(
    config: ExperimentConfig,
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """Return a zero-on-boundary, positive-inside approximate distance function."""
    geometry = config.geometry
    if geometry is None:
        raise ValueError("This experiment has no implicit geometry")
    if geometry.kind in {"circle", "ellipse"}:
        center_x, center_y, radius_x, radius_y = _geometry_parameters(config)
        radial_squared = (
            ((x - center_x) / radius_x).square()
            + ((y - center_y) / radius_y).square()
        )
        radial = torch.sqrt(radial_squared.clamp_min(1e-24))
        scale = radius_x if geometry.kind == "circle" else 1.0
        return scale * (1.0 - radial)
    if geometry.kind == "custom":
        assert geometry.profile is not None
        registered = _CUSTOM_GEOMETRIES.get(geometry.profile)
        if registered is None:
            raise ValueError(
                f"{config.name}: unknown implicit geometry {geometry.profile!r}"
            )
        return registered[0](config, x, y)
    raise ValueError(f"Unsupported implicit geometry: {geometry.kind!r}")


def normalized_geometry_mask(
    config: ExperimentConfig,
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    distance = geometry_distance(config, x, y)
    geometry = config.geometry
    assert geometry is not None
    if geometry.kind == "circle":
        assert geometry.radius is not None
        return distance / geometry.radius
    return distance


def geometry_normals(
    config: ExperimentConfig,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return outward unit normals obtained from the implicit function gradient."""
    distance = geometry_distance(config, x, y)
    x_gradient, y_gradient = torch.autograd.grad(
        distance,
        (x, y),
        grad_outputs=torch.ones_like(distance),
        create_graph=True,
        retain_graph=True,
    )
    magnitude = torch.sqrt(x_gradient.square() + y_gradient.square()).clamp_min(1e-12)
    return -x_gradient / magnitude, -y_gradient / magnitude


def sample_geometry_boundary(
    config: ExperimentConfig,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    geometry = config.geometry
    if geometry is None:
        raise ValueError("This experiment has no implicit geometry")
    if geometry.kind in {"circle", "ellipse"}:
        center_x, center_y, radius_x, radius_y = _geometry_parameters(config)
        angle = rng.uniform(0.0, 2.0 * np.pi, count)
        return np.column_stack(
            (
                center_x + radius_x * np.cos(angle),
                center_y + radius_y * np.sin(angle),
            )
        )
    assert geometry.profile is not None
    registered = _CUSTOM_GEOMETRIES.get(geometry.profile)
    if registered is None:
        raise ValueError(f"{config.name}: unknown implicit geometry {geometry.profile!r}")
    points = np.asarray(registered[1](config, count, rng), dtype=float)
    if points.shape != (count, 2):
        raise ValueError("A custom boundary sampler must return shape (count, 2)")
    return points


def points_inside_geometry(config: ExperimentConfig, points: np.ndarray) -> np.ndarray:
    x = torch.tensor(points[:, 0:1], dtype=torch.float64)
    y = torch.tensor(points[:, 1:2], dtype=torch.float64)
    with torch.no_grad():
        distance = geometry_distance(config, x, y)
    return distance[:, 0].numpy() >= 0.0
