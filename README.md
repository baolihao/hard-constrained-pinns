![Hard-Constrained PINNs for Stiff PDEs](docs/assets/banner.svg)

[![CI](https://github.com/baolihao/hard-constrained-pinns/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/baolihao/hard-constrained-pinns/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-245487)](pyproject.toml)
[![PyTorch 2.2 to below 3](https://img.shields.io/badge/PyTorch-%3E%3D2.2%2C%20%3C3-c74729)](pyproject.toml)
[![License BSD 3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-17756c)](LICENSE)
[![DOI 10.3934/fods.2026016](https://img.shields.io/badge/DOI-10.3934%2Ffods.2026016-17446c)](https://doi.org/10.3934/fods.2026016)

**What changes when a physics-informed neural network satisfies its initial condition from the start?**
Train PyTorch models on stiff PDEs, compare hard constraints with loss penalties,
and test how self-adaptive weights affect training.

[Quick start](#quick-start) · [Try in Colab](docs/colab.md) · [Benchmarks](#benchmarks) · [Boundary conditions](#boundary-conditions) · [Cite](#citation)

[**Stability in training PINNs for stiff PDEs: Why initial conditions matter**](https://doi.org/10.3934/fods.2026016)<br>
Baoli Hao, Chun Liu, Ulisses Braga-Neto, Lifan Wang, and Ming Zhong<br>
*Foundations of Data Science* **13** (2027), 32–65.

## Quick start

From the repository root, use Python 3.10+ to run a short CPU test.
Training works without MATLAB or downloaded data.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python run.py --config configs/benchmarks/ac_case1.yaml --smoke --device cpu --output-dir outputs/smoke
```

Check `outputs/smoke/history.json` for the Adam and L-BFGS steps.
For a full run, see [Training and evaluation](docs/reproduction.md).

## How the initial condition works

![Time and periodic features feed a neural network. Its output is scaled by time and added to the decaying initial profile.](docs/assets/method.svg)

In the periodic benchmarks, the network learns a correction to the given profile $u_0(x)$.

$$
u_\theta(t,x) = e^{-\lambda(t-t_0)} u_0(x) + \tau N_\theta(\tau,\Phi(x)),
\qquad \tau = \frac{t-t_0}{T-t_0}.
$$

At $t=t_0$, the correction vanishes and the exponential equals one.
Every set of network weights gives the same initial profile.
Fourier features $\Phi$ encode periodicity in the learned term.

Open [the project page](docs/index.html) locally to explore the time coefficients with a slider.

## Benchmarks

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/fields.png">
  <img src="docs/assets/fields.gif" alt="Linear advection, nonlinear Schrödinger wave magnitude and the 2D Allen–Cahn field">
</picture>

[Static view](docs/assets/fields.png) ·
[Regenerate the figures](docs/reproduction.md#documentation-figures)

<details>
<summary>Browse the paper configurations by section</summary>

| Paper section | Experiment | Time interval |
| --- | --- | --- |
| 4.2 | Allen–Cahn [Case I](configs/benchmarks/ac_case1.yaml) and [Case II](configs/benchmarks/ac_case2.yaml) | 0–1 |
| 4.3 | [Kuramoto–Sivashinsky](configs/benchmarks/kuramoto_sivashinsky.yaml) | 0–10 |
| 4.4 | [Cahn–Hilliard](configs/benchmarks/cahn_hilliard.yaml) | 0–1 |
| 4.5 | [Gray–Scott](configs/benchmarks/gray_scott.yaml) | 0–20 |
| 4.6 | [Nonlinear Schrödinger](configs/benchmarks/nonlinear_schrodinger.yaml) | 0–2 |
| 4.7 | [Linear advection](configs/benchmarks/linear_advection.yaml) | 0–1 |
| 4.9 | [2D Allen–Cahn](configs/supplementary/ac_2d.yaml) | 0–1 |
| 4.10 | [Allen–Cahn with Dirichlet boundaries](configs/supplementary/ac_dirichlet.yaml) | 0–1 |

</details>

The [Belousov–Zhabotinsky system](configs/extensions/belousov_zhabotinsky.yaml)
adds a three-component example beyond the paper benchmarks.

## Boundary conditions

**Hard** constraints are built into the model. **Soft** constraints add a penalty to the training loss.

| Domain | Hard | Soft |
| --- | --- | --- |
| 1D interval or 2D rectangle | Periodic, Dirichlet, Neumann, Robin | Same options plus nonlinear operators |
| Circle, ellipse or custom implicit domain | Dirichlet | Dirichlet, Neumann, Robin, nonlinear operators |

Choose each rectangular axis independently. For systems, assign conditions to
individual outputs. The following extensions have runnable configurations.

- [Mixed boundaries](configs/supplementary/ac_2d_mixed.yaml) fix the value on the left and right and the normal derivative at the top and bottom.
- [Gray–Scott](configs/supplementary/gray_scott_mixed.yaml) sets different conditions for the two species.
- [Circular domains](configs/supplementary/ac_2d_circle.yaml) support a hard boundary value or a [soft nonlinear flux law](configs/supplementary/ac_2d_circle_nonlinear.yaml).

## Guides

- [Constraints](docs/constraints.md) covers mixed boundaries, profiles and custom operators.
- [Geometry](docs/geometry.md) covers curved domains, sampling and R-functions.
- [Reproduction](docs/reproduction.md) covers references, checkpoints, ablations and figure generation.

## Citation

If you use this code in your research, please cite the paper using
[CITATION.cff](CITATION.cff) or the BibTeX entry below.

<details>
<summary>Show BibTeX</summary>

```bibtex
@article{hao2027stability,
  author  = {Hao, Baoli and Liu, Chun and Braga-Neto, Ulisses and Wang, Lifan and Zhong, Ming},
  title   = {Stability in training {PINNs} for stiff {PDEs}: Why initial conditions matter},
  journal = {Foundations of Data Science},
  year    = {2027},
  volume  = {13},
  pages   = {32--65},
  doi     = {10.3934/fods.2026016}
}
```

</details>

## License

The source code is released under the [BSD 3-Clause License](LICENSE).
