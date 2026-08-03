# Hard-Constrained PINNs for Stiff PDEs

Paper-aligned code for:

> Baoli Hao, Chun Liu, Ulisses Braga-Neto, Lifan Wang, and Ming Zhong,
> "Stability in training PINNs for stiff PDEs: Why initial conditions matter,"
> *Foundations of Data Science* (2026),
> [doi:10.3934/fods.2026016](https://doi.org/10.3934/fods.2026016).

The final paper is the source of truth for all equations, parameters, domains,
sampling budgets, and optimizer budgets. The reproducible implementation lives
under `src/hcpinns/`.

## Paper benchmarks

| Configuration | Paper section | Time interval | Best paper scheme |
| --- | ---: | ---: | --- |
| Allen-Cahn Case I | 4.2.1 | `[0, 1]` | PBC + IC1 + SA |
| Allen-Cahn Case II | 4.2.2 | `[0, 1]` | PBC + IC1 + SA |
| Kuramoto-Sivashinsky | 4.3 | `[0, 10]` | PBC + IC2 + SA |
| Cahn-Hilliard | 4.4 | `[0, 1]` | PBC + IC2 + SA |
| Gray-Scott | 4.5 | `[0, 20]` | PBC + IC2 + SA + mini-batch |
| Nonlinear Schrodinger | 4.6 | `[0, 2]` | PBC + IC1 + SA + mini-batch |
| Linear advection | 4.7 | `[0, 1]` | PBC + IC + SA |
| 2D Allen-Cahn | 4.9 | `[0, 1]` | 2D PBC + IC + SA |

Belousov-Zhabotinsky (BZ) is included under `configs/extensions/`. It is a
three-component extension, not one of the seven main benchmarks in Sections
4.2-4.7.

## Installation

Python 3.10 or newer is required. The paper used PyTorch 2.2.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

CUDA, Apple MPS, and CPU devices are selected automatically. Override the device
with `--device cuda`, `--device mps`, or `--device cpu`.

## Reference solutions 

The repository intentionally contains no `.mat`, `.npy`, or `.pt` data files.
With Chebfun on the MATLAB path, generate canonical reference solutions locally:

```matlab
cd matlab/generate_reference
generate_all
```

Generated `.mat` files go to `data/reference/`, use one common `solution` schema,
carry equation/parameter metadata, and are ignored by Git. Linear advection uses
its analytic solution and needs no generated file.

## Run an experiment

First run a short structural test:

```bash
python run.py \
  --config configs/benchmarks/ac_case1.yaml \
  --smoke \
  --device cpu
```

Then run the complete paper budget:

```bash
python run.py \
  --config configs/benchmarks/ac_case1.yaml
```

The full budget is 50,000 Adam steps followed by 5,000 L-BFGS steps with 16,384
interior collocation points. It is computationally expensive. Results are written
to `outputs/<experiment>/` and include the model, training history, prediction,
and metrics when verified reference data are available.

Evaluation is opt-in, so a clean clone runs without data:

```bash
python run.py --config configs/benchmarks/ac_case1.yaml --evaluate
```

Resume training with `--checkpoint outputs/ac_case1/model.pt`, or add
`--evaluate-only` to evaluate a checkpoint without optimization. A 2D run writes
`prediction_2d.npz` on a configurable grid.

## Experiment matrices

One matrix runner expands configurations into independent run directories:

```bash
# Complete PBC x IC x SA ablation grid
python scripts/run_matrix.py ablation --config configs/benchmarks/ac_case1.yaml --dry-run

# c=30,40,50,60 with 10 independent seeds (40 runs)
python scripts/run_matrix.py sweep --config configs/benchmarks/linear_advection.yaml

# Fourier-feature sensitivity
python scripts/run_matrix.py sensitivity --config configs/benchmarks/ac_case1.yaml

# HCPINN, Causal PINN, and enhanced RBA
python scripts/run_matrix.py comparison --config configs/benchmarks/ac_case1.yaml
```

Remove `--dry-run` to train. Use `--smoke` before launching a large matrix. The
Causal and RBA hyperparameters live in `MethodConfig`, so comparisons are recorded
in each run's `config.json`.

## Boundary constraints

The model accepts one shared boundary specification for hard enforcement and soft
boundary losses. Existing paper configurations using `hard_periodic`, `hard_initial`,
and `hard_dirichlet` are translated automatically. New experiments should use the
explicit form:

```yaml
constraints:
  initial: {enforcement: hard}
  x:
    type: separated
    lower: {kind: dirichlet, enforcement: hard, value: -1.0}
    upper:
      kind: robin
      enforcement: hard
      alpha: 1.0
      beta: 0.1
      value: -1.2
```

`kind` may be `dirichlet`, `neumann`, or `robin`; lower and upper sides may use
different kinds. `value` is the target for
`alpha * u + beta * outward_normal_derivative(u)`. A side with
`enforcement: soft` uses the same operator to construct its training loss. Named,
time-dependent targets can be installed with
`hcpinns.constraints.register_boundary_profile` and referenced by name in `value`.
Profiles receive `(config, t, x, y)`, so 2D boundary values may vary along the
tangential spatial coordinate.

For systems, a side accepts a list of operators selected by zero-based output
indices. This includes auxiliary outputs such as the Cahn--Hilliard chemical
potential. A complete system example is available in
`configs/supplementary/gray_scott_mixed.yaml`:

```yaml
x:
  type: separated
  lower:
    - {kind: dirichlet, components: [0], value: 1.0}
    - {kind: neumann, components: [1], value: 0.0}
  upper:
    - {kind: robin, components: [0], alpha: 1.0, beta: 0.5, value: 1.0}
    - {kind: dirichlet, components: [1], value: 0.0}
```

Periodic constraints remain a coordinate-level Fourier embedding:

```yaml
constraints:
  initial: {enforcement: hard}
  x: {type: periodic, enforcement: hard}
```

On a 2D rectangle, specify `x` and `y` independently. Either direction can be
periodic while the other uses separated conditions, or both can use separated
Dirichlet/Neumann/Robin operators. See
`configs/supplementary/ac_2d_mixed.yaml` for a runnable example.

Hard initial/boundary traces, 2D corner data, and mixed periodic-axis targets are
checked for compatibility before model construction.

### Implicit and curved geometries

Circle and ellipse domains use a positive-inside approximate distance function.
Interior/initial points are sampled by rejection inside the geometry and surface
points are sampled on the curved boundary:

```yaml
geometry: {kind: circle, center_x: 0.0, center_y: 0.0, radius: 0.9}
constraints:
  initial: {enforcement: soft}
  x: {type: none}
  y: {type: none}
  surface:
    - {kind: dirichlet, enforcement: hard, value: 0.0}
```

For curved domains, hard enforcement currently supports Dirichlet data. The model
uses `u = lift + distance * free_network`, with an additional time mask when the
initial condition is hard. Curved Neumann and Robin operators use the common soft
loss path with normals obtained from the implicit-function gradient.

Custom geometries can be installed with
`hcpinns.geometry.register_implicit_geometry`. The geometry module also exports
`r_intersection`, `r_union`, and `r_difference` for composing positive-inside
implicit functions. See `configs/supplementary/ac_2d_circle.yaml`.

Nonlinear operators on rectangular or implicit boundaries intentionally use soft
enforcement. The built-in
`cubic_robin` operator represents
`alpha * u^3 + beta * outward_normal_derivative(u)`; additional operators can be
installed with `hcpinns.constraints.register_nonlinear_boundary_operator`. See
`configs/supplementary/ac_2d_circle_nonlinear.yaml`.

Once the required runs (and generated references for solution panels) exist,
build the paper-facing result bundle:

```bash
python scripts/build_paper_artifacts.py
```

The editable manifest `configs/paper_artifacts.yaml` maps run names to Tables 1-8
and Figures 1-11. Missing inputs are listed in `paper_artifacts/missing.txt`; the
script never fabricates unavailable results.

## Repository layout

```text
src/hcpinns/             model, constraints, geometry, equations, sampling, and training
configs/benchmarks/      paper benchmark configurations
configs/supplementary/   2D and boundary-condition experiments
configs/extensions/      BZ extension
data/reference/          generated ground truth (ignored except README)
matlab/generate_reference/ paper-aligned reference generators
scripts/                 experiment matrices and paper-artifact builder
tests/                   fast correctness and smoke tests
```

The canonical interface is configuration plus command-line runners.

## License

The source code is released under the [BSD 3-Clause License](LICENSE). This
license permits reuse and redistribution while prohibiting use of the authors'
or contributors' names to endorse derived products without permission.

The publisher PDF is not part of the source-code distribution; link to the DOI
above when publishing the repository.
