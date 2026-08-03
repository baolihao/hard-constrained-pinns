# Hard-Constrained PINNs for Stiff PDEs

Paper-aligned code for:

> Baoli Hao, Chun Liu, Ulisses Braga-Neto, Lifan Wang, and Ming Zhong,
> "Stability in training PINNs for stiff PDEs: Why initial conditions matter,"
> *Foundations of Data Science* (2026),
> [doi:10.3934/fods.2026016](https://doi.org/10.3934/fods.2026016).

The final paper is the source of truth for all equations, parameters, domains,
sampling budgets, and optimizer budgets. The reproducible implementation lives
under `src/hcpinns/`; the duplicated legacy notebooks have been removed.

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

## Reference solutions (generated, not committed)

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

## P1 experiment matrices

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
src/hcpinns/             shared model, equations, sampling, data, and training
configs/benchmarks/      paper benchmark configurations
configs/supplementary/   2D and boundary-condition experiments
configs/extensions/      BZ extension
data/reference/          generated ground truth (ignored except README)
matlab/generate_reference/ paper-aligned reference generators
scripts/                 experiment matrices and paper-artifact builder
tests/                   fast correctness and smoke tests
```

See [docs/MIGRATION.md](docs/MIGRATION.md) for the migration audit. The duplicated
notebooks and binary artifacts were intentionally removed; this repository's
canonical interface is configuration plus command-line runners.

## License

The source code is released under the [BSD 3-Clause License](LICENSE). This
license permits reuse and redistribution while prohibiting use of the authors'
or contributors' names to endorse derived products without permission.

The publisher PDF is not part of the source-code distribution; link to the DOI
above when publishing the repository.
