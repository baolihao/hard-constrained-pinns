# Hard-Constrained PINNs for Stiff PDEs

PyTorch implementation of the experiments in:

> Baoli Hao, Chun Liu, Ulisses Braga-Neto, Lifan Wang, and Ming Zhong,
> “Stability in training PINNs for stiff PDEs: Why initial conditions matter,”
> *Foundations of Data Science* (2026),
> [doi:10.3934/fods.2026016](https://doi.org/10.3934/fods.2026016).

The repository reproduces the paper benchmarks and provides a configuration-driven
framework for hard initial and boundary constraints. The paper remains the source of
truth for its equations, parameters, domains, and training budgets.

## What the code supports

| Capability | Domain | Enforcement |
| --- | --- | --- |
| Initial conditions | 1D and 2D | hard or soft |
| Periodic boundaries | 1D and rectangular 2D | hard Fourier embedding or soft loss |
| Dirichlet, Neumann, Robin, and mixed boundaries | 1D and rectangular 2D | hard or soft |
| Different conditions on each solution component | all supported domains | hard or soft |
| One periodic axis and one nonperiodic axis | rectangular 2D | hard or soft per axis |
| Circle, ellipse, and registered implicit geometries | 2D | hard Dirichlet; soft Dirichlet/Neumann/Robin |
| Nonlinear boundary operators | rectangular or implicit boundaries | soft |
| Time- and space-dependent boundary targets | all supported domains | named profiles |

Hard initial/boundary traces, component indices, 2D corner data, and mixed-periodic
targets are checked before training.

Current limits:

- Curved hard Neumann, Robin, and nonlinear constraints are not implemented; these
  use soft enforcement.
- A custom implicit geometry must provide both a positive-inside distance function
  and a matching boundary sampler.
- Reference solutions are generated locally and are not committed to Git.

## Quick start

Python 3.10 or newer is required. The paper used PyTorch 2.2.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run the local checks with `python -m pytest -q` and `python -m ruff check .`.

Validate a configuration, run a short smoke test, and then launch the full budget:

```bash
python run.py --config configs/benchmarks/ac_case1.yaml --validate-only
python run.py --config configs/benchmarks/ac_case1.yaml --smoke --device cpu
python run.py --config configs/benchmarks/ac_case1.yaml
```

The full paper budget uses 50,000 Adam steps followed by 5,000 L-BFGS steps and is
computationally expensive. Device selection is automatic; override it with
`--device cpu`, `--device cuda`, or `--device mps`.

Results are written to `outputs/<experiment>/`. Resume with:

```bash
python run.py \
  --config configs/benchmarks/ac_case1.yaml \
  --checkpoint outputs/ac_case1/model.pt
```

## Available configurations

### Paper benchmarks

| Configuration | Paper section | Time interval | Reported best scheme |
| --- | ---: | ---: | --- |
| [Allen–Cahn Case I](configs/benchmarks/ac_case1.yaml) | 4.2.1 | `[0, 1]` | PBC + IC1 + SA |
| [Allen–Cahn Case II](configs/benchmarks/ac_case2.yaml) | 4.2.2 | `[0, 1]` | PBC + IC1 + SA |
| [Kuramoto–Sivashinsky](configs/benchmarks/kuramoto_sivashinsky.yaml) | 4.3 | `[0, 10]` | PBC + IC2 + SA |
| [Cahn–Hilliard](configs/benchmarks/cahn_hilliard.yaml) | 4.4 | `[0, 1]` | PBC + IC2 + SA |
| [Gray–Scott](configs/benchmarks/gray_scott.yaml) | 4.5 | `[0, 20]` | PBC + IC2 + SA + mini-batch |
| [Nonlinear Schrödinger](configs/benchmarks/nonlinear_schrodinger.yaml) | 4.6 | `[0, 2]` | PBC + IC1 + SA + mini-batch |
| [Linear advection](configs/benchmarks/linear_advection.yaml) | 4.7 | `[0, 1]` | PBC + IC + SA |
| [2D Allen–Cahn](configs/supplementary/ac_2d.yaml) | 4.9 | `[0, 1]` | 2D PBC + IC + SA |

### Boundary and geometry examples

| Configuration | Demonstrates |
| --- | --- |
| [1D Allen–Cahn Dirichlet](configs/supplementary/ac_dirichlet.yaml) | 1D hard Dirichlet boundaries |
| [2D Allen–Cahn mixed](configs/supplementary/ac_2d_mixed.yaml) | x-Dirichlet and y-Neumann hard constraints |
| [Gray–Scott mixed](configs/supplementary/gray_scott_mixed.yaml) | component-wise system boundaries |
| [2D Allen–Cahn circle](configs/supplementary/ac_2d_circle.yaml) | implicit circle with hard Dirichlet boundary |
| [2D Allen–Cahn nonlinear](configs/supplementary/ac_2d_circle_nonlinear.yaml) | nonlinear curved boundary with soft enforcement |
| [Belousov–Zhabotinsky](configs/extensions/belousov_zhabotinsky.yaml) | three-component BZ extension |

The BZ experiment is an extension, not one of the seven main configurations in
Sections 4.2–4.7.

## Configure constraints

All new experiments should use the `constraints` block. Lower and upper boundaries
may use different operators, enforcement modes, and output components:

```yaml
constraints:
  initial: {enforcement: hard}
  x:
    type: separated
    lower:
      - {kind: dirichlet, components: [0], enforcement: hard, value: 1.0}
      - {kind: neumann, components: [1], enforcement: hard, value: 0.0}
    upper:
      - {kind: robin, components: [0], alpha: 1.0, beta: 0.5, value: 1.0}
      - {kind: dirichlet, components: [1], value: 0.0}
```

The boundary equation is

```text
alpha * u + beta * outward_normal_derivative(u) = value
```

Dirichlet and Neumann select the corresponding special cases automatically. In 2D,
add a separate `y` specification. A hard-periodic axis is simply:

```yaml
x: {type: periodic, enforcement: hard}
```

For an implicit domain, disable rectangular sides and configure `surface`:

```yaml
geometry: {kind: circle, center_x: 0.0, center_y: 0.0, radius: 0.9}
constraints:
  initial: {enforcement: soft}
  x: {type: none}
  y: {type: none}
  surface:
    - {kind: dirichlet, enforcement: hard, value: 0.0}
```

Extension APIs:

- `hcpinns.constraints.register_boundary_profile`: register a target with signature
  `(config, t, x, y)`.
- `hcpinns.geometry.register_implicit_geometry`: register a distance function and
  boundary sampler.
- `hcpinns.geometry.r_intersection`, `r_union`, and `r_difference`: compose implicit
  geometries.
- `hcpinns.constraints.register_nonlinear_boundary_operator`: register a soft
  nonlinear operator. The built-in `cubic_robin` computes
  `alpha * u^3 + beta * outward_normal_derivative(u)`.

Legacy paper fields such as `hard_periodic`, `hard_initial`, and `hard_dirichlet`
remain supported and are translated to the same internal constraint model.

## Reference solutions and evaluation

Training does not require reference data. To reproduce error metrics, install
Chebfun on the MATLAB path and generate the canonical `.mat` files:

```matlab
cd matlab/generate_reference
generate_all
```

Files are written to `data/reference/` with a common `solution` schema and are
ignored by Git. Linear advection uses an analytic solution.

After generating the required reference, evaluate during training with:

```bash
python run.py --config configs/benchmarks/ac_case1.yaml --evaluate
```

Use `--evaluate --evaluate-only --checkpoint <path>` to evaluate an existing checkpoint.
Rectangular and implicit 2D runs write `prediction_2d.npz`; values outside an
implicit domain are stored as `NaN`.

## Experiment matrices

The matrix runner expands configurations into independent output directories:

```bash
python scripts/run_matrix.py ablation --config configs/benchmarks/ac_case1.yaml --dry-run
python scripts/run_matrix.py sweep --config configs/benchmarks/linear_advection.yaml
python scripts/run_matrix.py sensitivity --config configs/benchmarks/ac_case1.yaml
python scripts/run_matrix.py comparison --config configs/benchmarks/ac_case1.yaml
```

The modes cover the PBC × IC × SA ablation, configured parameter sweeps, Fourier-mode
sensitivity, and HCPINN/Causal PINN/enhanced-RBA comparisons. Use `--smoke` before a
large matrix and remove `--dry-run` to train.

Build the paper-facing table and figure bundle after the required runs exist:

```bash
python scripts/build_paper_artifacts.py
```

## Repository layout

```text
src/hcpinns/               models, constraints, geometry, equations, and training
configs/benchmarks/        paper benchmark configurations
configs/supplementary/     boundary-condition and geometry examples
configs/extensions/        experiments outside the main benchmark set
matlab/generate_reference/ Chebfun reference generators
scripts/                   matrix runners and paper-artifact builder
tests/                     correctness, compatibility, and smoke tests
```

The canonical interface is YAML configuration plus the command-line runners.

## License

The source code is released under the [BSD 3-Clause License](LICENSE). The publisher
PDF is not part of the repository; use the DOI above when citing the paper.
