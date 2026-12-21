"""Render the banner and animated PDE gallery from the benchmark definitions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.animation import PillowWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from scipy.fft import fftfreq, irfft2, rfft2, rfftfreq
from scipy.io import loadmat

from hcpinns.config import load_config
from hcpinns.data import analytic_reference
from hcpinns.equations import initial_condition

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"
PAPER = "#fcfbf7"
INK = "#212529"
BLUE = "#234e76"
RUST = "#ad4427"
SIGNED = LinearSegmentedColormap.from_list("signed", [BLUE, "#82a9c6", PAPER, "#e5a589", RUST])
MAGNITUDE = LinearSegmentedColormap.from_list("magnitude", [PAPER, "#8cb2cc", BLUE])


def banner(modulus: np.ndarray) -> None:
    """Stack |q(x,t)| traces, with earlier times in the foreground."""
    traces = []
    for i, signal in enumerate(modulus[::4, ::5].T[::-1]):
        u = i / 40
        x = np.linspace(783, 1204, len(signal)) - 148 * u
        y = 107 + 142 * u - 66 * signal
        path = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y, strict=True))
        stroke = f' stroke="{RUST}" stroke-width="2.6"' if i == 40 else ""
        # Fill below the troughs, not across the chord joining the two endpoints.
        traces.append(f'<path d="M{path} V280 H{x[0]:.1f} Z" fill="{PAPER}" stroke="none"/>')
        traces.append(f'<polyline points="{path}"{stroke}/>')
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg"
  viewBox="0 0 1240 280" width="1240" height="280">
<title>Hard-Constrained PINNs for Stiff PDEs</title>
<desc>Forty-one nonlinear Schrödinger reference profiles of |q| from t=0 to 2.</desc>
<rect width="1240" height="280" fill="{PAPER}"/>
<g stroke="{BLUE}" fill="none" stroke-width="1.35" stroke-linejoin="round">
  {chr(10).join(traces)}
</g>
<text x="42" y="60" font-family="Helvetica, Arial, sans-serif" fill="{RUST}"
  font-size="19" font-weight="bold" letter-spacing="3">HC-PINN</text>
<g font-family="Times New Roman, Liberation Serif, serif" font-size="66"
   letter-spacing="-1.9" fill="{INK}">
  <text x="38" y="143">Hard-Constrained</text>
  <text x="38" y="217">PINNs <tspan font-style="italic">for</tspan> Stiff PDEs</text>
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


def style_panel(ax, name: str) -> None:
    ax.set_facecolor(PAPER)
    ax.set_title(name, fontsize=17, family="STIXGeneral", color=INK, pad=13)
    ax.tick_params(length=3, width=0.8, colors=INK, pad=5, labelsize=11)
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.8)


def gallery(x: np.ndarray, t: np.ndarray, modulus: np.ndarray) -> None:
    advection = analytic_reference(load_config(ROOT / "configs/benchmarks/linear_advection.yaml"))
    assert advection is not None
    ac = load_config(ROOT / "configs/supplementary/ac_2d.yaml")
    steps = len(advection.t) - 1
    wave_indices = np.rint(np.linspace(0, len(t) - 1, steps + 1)).astype(int)
    times = np.linspace(ac.domain.t_min, ac.domain.t_max, steps + 1)
    fig = Figure(figsize=(12, 3.6), facecolor=PAPER)
    FigureCanvasAgg(fig)
    axes = []
    clocks = []
    names = ("Linear advection", "Nonlinear Schrödinger", "2D Allen–Cahn")
    for i, name in enumerate(names):
        ax = fig.add_axes([0.043 + i * 0.33, 0.225, 0.268, 0.61])
        style_panel(ax, name)
        axes.append(ax)
        clocks.append(
            ax.text(
                0.5,
                -0.275,
                "",
                ha="center",
                color=INK,
                fontsize=14,
                family="STIXGeneral",
                transform=ax.transAxes,
            )
        )

    curves = []
    for ax, grid, ticks, limits, color in [
        (axes[0], advection.x, ["0", "$x$", "2π"], [-1, 0, 1], BLUE),
        (axes[1], x, ["−π", "$x$", "π"], [0, 1.2, 2.4], RUST),
    ]:
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(limits[0] - 0.12, limits[-1] + 0.12)
        ax.set_xticks([grid[0], grid.mean(), grid[-1]], ticks)
        ax.set_yticks(limits, [f"{v:g}" for v in limits])
        ax.spines[["right", "top"]].set_visible(False)
        ax.axhline(0, color="#acaea9", linewidth=0.7)
        (curve,) = ax.plot(grid, np.zeros_like(grid), color=color, linewidth=2.0)
        curves.append(curve)

    fields = allen_cahn_frames(steps)
    panel = axes[2]
    image = panel.imshow(
        next(fields),
        extent=(-1, 1, -1, 1),
        origin="lower",
        cmap=SIGNED.resampled(65),
        vmin=-1,
        vmax=1,
        interpolation="nearest",
    )
    panel.set_xticks([-1, 0, 1], ["−1", "$x$", "1"])
    panel.set_yticks([-1, 0, 1], ["−1", "$y$", "1"])
    bar = fig.colorbar(image, cax=panel.inset_axes([1.04, 0, 0.045, 1]), ticks=[-1, 0, 1])
    bar.ax.tick_params(length=0, labelsize=10, colors=INK)
    bar.outline.set_visible(False)

    writer = PillowWriter(fps=14)
    with writer.saving(fig, ASSETS / "fields.gif", dpi=100):
        for i, j in enumerate(wave_indices):
            curves[0].set_ydata(advection.values[:, i, 0])
            curves[1].set_ydata(modulus[:, j])
            if i:
                image.set_data(next(fields))
            for clock, time in zip(clocks, (advection.t[i], t[j], times[i]), strict=True):
                clock.set_text(f"$t$ = {time:.2f}")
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
    fig = Figure(figsize=(12, 3.15), facecolor=PAPER)
    for i, (name, values, bounds, ticks, axis) in enumerate(fields):
        ax = fig.add_axes([0.034 + i * 0.331, 0.17, 0.252, 0.63])
        style_panel(ax, name)
        image = ax.imshow(
            values,
            extent=bounds,
            aspect="auto",
            origin="lower",
            cmap=MAGNITUDE if i == 1 else SIGNED,
        )
        ax.set_xticks([bounds[0], np.mean(bounds[:2]), bounds[1]], [ticks[0], "$x$", ticks[1]])
        ax.set_yticks(
            [bounds[2], np.mean(bounds[2:]), bounds[3]],
            [f"{bounds[2]:g}", f"${axis}$", f"{bounds[3]:g}"],
        )
        bar = fig.colorbar(image, cax=ax.inset_axes([1.025, 0, 0.033, 1]))
        bar.set_ticks([0, 2.4] if i == 1 else [-1, 0, 1])
        bar.ax.tick_params(length=0, labelsize=10, colors=INK)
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
