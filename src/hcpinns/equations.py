from __future__ import annotations

import math

import torch

from .config import ExperimentConfig


PAPER_EQUATIONS = {
    "allen_cahn",
    "kuramoto_sivashinsky",
    "cahn_hilliard",
    "gray_scott",
    "nonlinear_schrodinger",
    "linear_advection",
    "belousov_zhabotinsky",
    "allen_cahn_2d",
}


def initial_condition(
    config: ExperimentConfig, x: torch.Tensor, y: torch.Tensor | None = None
) -> torch.Tensor:
    equation = config.equation
    if equation == "allen_cahn":
        case = int(config.parameters["case"])
        if case == 1:
            value = x.square() * torch.cos(math.pi * x)
        elif case == 2:
            value = x.square() * torch.sin(2.0 * math.pi * x)
        else:
            raise ValueError(f"Unsupported Allen-Cahn case: {case}")
        return value
    if equation == "kuramoto_sivashinsky":
        return torch.cos(x / 16.0) * (1.0 + torch.sin((x - 1.0) / 16.0))
    if equation == "cahn_hilliard":
        return -torch.cos(2.0 * math.pi * x)
    if equation == "gray_scott":
        profile = torch.sin(math.pi * (x - 50.0) / 100.0).pow(4)
        return torch.cat((1.0 - 0.5 * profile, 0.25 * profile), dim=1)
    if equation == "nonlinear_schrodinger":
        real = 2.0 / (2.0 - math.sqrt(2.0) * torch.cos(x)) - 1.0
        return torch.cat((real, torch.zeros_like(real)), dim=1)
    if equation == "linear_advection":
        return torch.sin(x)
    if equation == "belousov_zhabotinsky":
        first = torch.exp(-100.0 * (x + 0.5).square())
        second = torch.exp(-100.0 * x.square())
        third = torch.exp(-100.0 * (x - 0.5).square())
        return torch.cat((first, second, third), dim=1)
    if equation == "allen_cahn_2d":
        if y is None:
            raise ValueError("2D Allen-Cahn requires y coordinates")
        return torch.sin(4.0 * math.pi * x) * torch.cos(4.0 * math.pi * y)
    raise ValueError(f"No initial condition registered for {equation!r}")


def physical_dimension(equation: str) -> int:
    if equation == "belousov_zhabotinsky":
        return 3
    return 2 if equation in {"gray_scott", "nonlinear_schrodinger"} else 1


def residual_dimension(equation: str) -> int:
    if equation == "belousov_zhabotinsky":
        return 3
    return 2 if equation in {"cahn_hilliard", "gray_scott", "nonlinear_schrodinger"} else 1


def _grad(value: torch.Tensor, variable: torch.Tensor) -> torch.Tensor:
    gradient = torch.autograd.grad(
        value,
        variable,
        grad_outputs=torch.ones_like(value),
        create_graph=True,
        retain_graph=True,
    )[0]
    if gradient is None:
        raise RuntimeError("Autograd returned no derivative")
    return gradient


def residuals(
    config: ExperimentConfig,
    model: torch.nn.Module,
    t: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor | None = None,
) -> torch.Tensor:
    values = model(t, x, y)
    equation = config.equation
    p = config.parameters

    if equation == "allen_cahn":
        u = values[:, 0:1]
        u_t = _grad(u, t)
        u_xx = _grad(_grad(u, x), x)
        result = u_t - p["gamma1"] * u_xx + p["gamma2"] * (u.pow(3) - u)
        return result

    if equation == "kuramoto_sivashinsky":
        u = values[:, 0:1]
        u_t = _grad(u, t)
        u_x = _grad(u, x)
        u_xx = _grad(u_x, x)
        u_xxxx = _grad(_grad(u_xx, x), x)
        return u_t + u_xx + u_xxxx + u * u_x

    if equation == "cahn_hilliard":
        if values.shape[1] != 2:
            raise ValueError("Cahn-Hilliard requires outputs [u, chemical_potential]")
        u = values[:, 0:1]
        chemical_potential = values[:, 1:2]
        u_t = _grad(u, t)
        u_xx = _grad(_grad(u, x), x)
        potential_xx = _grad(_grad(chemical_potential, x), x)
        evolution = u_t - p["epsilon1"] * potential_xx
        definition = chemical_potential + u + p["epsilon2"] * u_xx - u.pow(3)
        return torch.cat((evolution, definition), dim=1)

    if equation == "gray_scott":
        u, v = values[:, 0:1], values[:, 1:2]
        u_t, v_t = _grad(u, t), _grad(v, t)
        u_xx = _grad(_grad(u, x), x)
        v_xx = _grad(_grad(v, x), x)
        uv2 = u * v.square()
        first = u_t - p["epsilon1"] * u_xx - p["b"] * (1.0 - u) + uv2
        second = v_t - p["epsilon2"] * v_xx + (p["b"] + p["k"]) * v - uv2
        return torch.cat((first, second), dim=1)

    if equation == "nonlinear_schrodinger":
        real, imag = values[:, 0:1], values[:, 1:2]
        real_t, imag_t = _grad(real, t), _grad(imag, t)
        real_xx = _grad(_grad(real, x), x)
        imag_xx = _grad(_grad(imag, x), x)
        magnitude = real.square() + imag.square()
        first = real_t + imag_xx + magnitude * imag
        second = imag_t - real_xx - magnitude * real
        return torch.cat((first, second), dim=1)

    if equation == "linear_advection":
        u = values[:, 0:1]
        return _grad(u, t) + p["c"] * _grad(u, x)

    if equation == "belousov_zhabotinsky":
        u, v, w = values[:, 0:1], values[:, 1:2], values[:, 2:3]
        u_t, v_t, w_t = _grad(u, t), _grad(v, t), _grad(w, t)
        u_xx = _grad(_grad(u, x), x)
        v_xx = _grad(_grad(v, x), x)
        w_xx = _grad(_grad(w, x), x)
        first = u_t - p["diffusion_u"] * u_xx - u - v + u * v + u.square()
        second = v_t - p["diffusion_v"] * v_xx - w + v + u * v
        third = w_t - p["diffusion_w"] * w_xx - u + w
        return torch.cat((first, second, third), dim=1)

    if equation == "allen_cahn_2d":
        if y is None:
            raise ValueError("2D Allen-Cahn requires y coordinates")
        u = values[:, 0:1]
        u_t = _grad(u, t)
        u_xx = _grad(_grad(u, x), x)
        u_yy = _grad(_grad(u, y), y)
        return u_t - p["gamma1"] * (u_xx + u_yy) + p["gamma2"] * (u.pow(3) - u)

    raise ValueError(f"No residual registered for {equation!r}")
