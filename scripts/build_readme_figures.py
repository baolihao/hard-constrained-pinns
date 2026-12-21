"""Render the banner and animated PDE gallery from the benchmark definitions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.animation import PillowWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.figure import Figure
from scipy.fft import fftfreq, irfft2, rfft2, rfftfreq
from scipy.io import loadmat

from hcpinns.config import load_config
from hcpinns.data import analytic_reference
from hcpinns.equations import initial_condition

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"


def banner(modulus: np.ndarray) -> None:
    """Stack |q(x,t)| traces, with earlier times in the foreground."""
    palette = LinearSegmentedColormap.from_list("lines", ["#3575a7", "#4bebd1", "#ffcf78"])
    traces = []
    for i, signal in enumerate(modulus[::4, ::5].T[::-1]):
        u = i / 40
        x = np.linspace(752, 1412, len(signal)) - 161 * u
        y = 151 + 166 * u - 98 * signal
        path = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y, strict=True))
        traces.append(f'<polyline points="{path}" stroke="{to_hex(palette(u))}" fill="#0c2541"/>')
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg"
  viewBox="0 0 1240 280" width="1240" height="280">
<title>Hard-Constrained PINNs for Stiff PDEs</title>
<desc>Forty-one nonlinear Schrödinger reference profiles of |q| from t=0 to 2.</desc>
<defs>
  <linearGradient id="bg" x2="1" y2="1">
    <stop stop-color="#071932"/><stop offset="1" stop-color="#103150"/>
  </linearGradient>
  <clipPath id="frame"><rect width="1240" height="280" rx="15"/></clipPath>
</defs>
<g clip-path="url(#frame)">
  <rect width="1240" height="280" fill="url(#bg)"/>
  <g stroke-width="1.7" stroke-linejoin="round">
    {chr(10).join(traces)}
  </g>
  <g font-family="Helvetica, Arial, sans-serif">
    <path d="M52 61h44" stroke="#55e3d0" stroke-width="4"/>
    <text x="110" y="68" fill="#77e4dc" font-size="19" letter-spacing="3">HC-PINN</text>
    <g font-size="60" font-weight="700" letter-spacing="-2" fill="#f6fbff">
      <text x="48" y="149">Hard-Constrained</text>
      <text x="48" y="217">PINNs for Stiff PDEs</text>
    </g>
  </g>
</g>
</svg>
"""
    (ASSETS / "banner.svg").write_text(svg, encoding="utf-8")


def allen_cahn_frames(steps: int, size: int = 192):
    """Periodic Strang splitting for the gallery, not a training/evaluation dataset."""
    ac = load_config(ROOT / "configs/supplementary/ac_2d.yaml")
    domain = ac.domain
    grid = torch.linspace(-1, 1, size + 1, dtype=torch.float64)[:-1]
    xx, yy = torch.meshgrid(grid, grid, indexing="xy")
    u = initial_condition(ac, xx, yy).numpy()
    dt = domain.duration / steps
    kx = 2 * np.pi * rfftfreq(size, domain.period / size)
    ky = 2 * np.pi * fftfreq(size, domain.y_period / size)
    half_heat = np.exp(-0.5 * dt * ac.parameters["gamma1"] * (kx**2 + ky[:, None] ** 2))
    decay = np.exp(-2 * dt * ac.parameters["gamma2"])
    yield u
    for _ in range(steps):
        u = irfft2(half_heat * rfft2(u), s=u.shape)
        # Exact flow of u_t = gamma2 * (u - u^3).
        u = u / np.sqrt(decay + (1 - decay) * u**2)
        u = irfft2(half_heat * rfft2(u), s=u.shape)
        yield u


def gallery(x: np.ndarray, t: np.ndarray, modulus: np.ndarray) -> None:
    advection = analytic_reference(load_config(ROOT / "configs/benchmarks/linear_advection.yaml"))
    assert advection is not None
    ac = load_config(ROOT / "configs/supplementary/ac_2d.yaml")
    steps = len(advection.t) - 1
    wave_indices = np.rint(np.linspace(0, len(t) - 1, steps + 1)).astype(int)
    times = np.linspace(ac.domain.t_min, ac.domain.t_max, steps + 1)
    fig = Figure(figsize=(12, 3.6), facecolor="#f4f8fc")
    FigureCanvasAgg(fig)
    navy = "#0b2144"
    ink = "#354c68"
    palette = LinearSegmentedColormap.from_list(
        "ocean", [navy, "#20599a", "#109797", "#68ddc0", "#ffdc83"], N=48
    )
    axes = []
    clocks = []
    names = ("Linear advection", "Nonlinear Schrödinger", "2D Allen–Cahn")
    for i, name in enumerate(names):
        ax = fig.add_axes([0.043 + i * 0.33, 0.21, 0.268, 0.61], facecolor=navy)
        ax.set_title(name, fontsize=15, weight="bold", color=navy, pad=15)
        ax.tick_params(length=0, colors=ink, pad=6, labelsize=11)
        ax.spines[:].set_visible(False)
        axes.append(ax)
        clocks.append(
            ax.text(
                0.5,
                -0.29,
                "",
                ha="center",
                color=ink,
                fontsize=12,
                family="monospace",
                transform=ax.transAxes,
            )
        )

    curves = []
    for ax, grid, ticks, limits, color in [
        (axes[0], advection.x, ["0", "x", "2π"], [-1, 0, 1], "#55e3d0"),
        (axes[1], x, ["−π", "x", "π"], [0, 1.2, 2.4], "#ffcf78"),
    ]:
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(limits[0] - 0.12, limits[-1] + 0.12)
        ax.set_xticks([grid[0], grid.mean(), grid[-1]], ticks)
        ax.set_yticks(limits, [f"{v:g}" for v in limits])
        ax.grid(color="#33506c", linewidth=0.7)
        (curve,) = ax.plot(grid, np.zeros_like(grid), color=color, linewidth=2.6)
        curves.append(curve)

    fields = allen_cahn_frames(steps)
    panel = axes[2]
    image = panel.imshow(
        next(fields),
        extent=(-1, 1, -1, 1),
        origin="lower",
        cmap=palette,
        vmin=-1,
        vmax=1,
        interpolation="nearest",
    )
    panel.set_xticks([-1, 0, 1], ["−1", "x", "1"])
    panel.set_yticks([-1, 0, 1], ["−1", "y", "1"])
    bar = fig.colorbar(image, cax=panel.inset_axes([1.04, 0, 0.045, 1]), ticks=[-1, 0, 1])
    bar.ax.tick_params(length=0, labelsize=10, colors=ink)
    bar.outline.set_visible(False)

    writer = PillowWriter(fps=14)
    with writer.saving(fig, ASSETS / "fields.gif", dpi=100):
        for i, j in enumerate(wave_indices):
            curves[0].set_ydata(advection.values[:, i, 0])
            curves[1].set_ydata(modulus[:, j])
            if i:
                image.set_data(next(fields))
            for clock, time in zip(clocks, (advection.t[i], t[j], times[i]), strict=True):
                clock.set_text(f"t = {time:.2f}")
            writer.grab_frame()


def still(x: np.ndarray, t: np.ndarray, modulus: np.ndarray) -> None:
    """Space-time views for readers who prefer reduced motion."""
    advection = analytic_reference(load_config(ROOT / "configs/benchmarks/linear_advection.yaml"))
    assert advection is not None
    fields = [
        (
            "Linear advection",
            advection.values[:, :, 0].T,
            [0, 2 * np.pi, 0, 1],
            ["0", "2π"],
            "t",
        ),
        (
            "Nonlinear Schrödinger",
            modulus.T,
            [x.min(), x.max(), t.min(), t.max()],
            ["−π", "π"],
            "t",
        ),
        (
            "2D Allen–Cahn",
            next(allen_cahn_frames(1, size=400)),
            [-1, 1, -1, 1],
            ["−1", "1"],
            "y",
        ),
    ]
    fig = Figure(figsize=(12, 3.15), facecolor="#f4f8fc")
    palette = LinearSegmentedColormap.from_list(
        "ocean", ["#0b2144", "#20599a", "#109797", "#68ddc0", "#ffdc83"]
    )
    for i, (name, values, bounds, ticks, axis) in enumerate(fields):
        ax = fig.add_axes([0.034 + i * 0.331, 0.17, 0.252, 0.63])
        image = ax.imshow(values, extent=bounds, aspect="auto", origin="lower", cmap=palette)
        ax.set_xticks([bounds[0], np.mean(bounds[:2]), bounds[1]], [ticks[0], "x", ticks[1]])
        ax.set_yticks(
            [bounds[2], np.mean(bounds[2:]), bounds[3]], [f"{bounds[2]:g}", axis, f"{bounds[3]:g}"]
        )
        ax.tick_params(length=0, colors="#354c68", pad=6, labelsize=12)
        ax.set_frame_on(False)
        ax.set_title(name, fontsize=15, weight="bold", color="#0b2144", pad=15)
        bar = fig.colorbar(image, cax=ax.inset_axes([1.025, 0, 0.033, 1]))
        bar.set_ticks([0, 2.4] if i == 1 else [-1, 0, 1])
        bar.ax.tick_params(length=0, labelsize=10, colors="#354c68")
        bar.outline.set_visible(False)
    fig.savefig(ASSETS / "fields.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reference", type=Path, nargs="?", default=ROOT / "data/reference/nonlinear_schrodinger.mat"
    )
    data = loadmat(parser.parse_args().reference, simplify_cells=True)
    modulus = np.abs(data["solution"])
    ASSETS.mkdir(parents=True, exist_ok=True)
    banner(modulus)
    gallery(data["x"], data["t"], modulus)
    still(data["x"], data["t"], modulus)
