# Training and evaluation

Run commands from the repository root after the [quick start](../README.md#quick-start).
Use `python -m pytest -q` and `python -m ruff check .` to check the installation.

## Single runs

```bash
python run.py --config configs/benchmarks/ac_case1.yaml --validate-only
python run.py --config configs/benchmarks/ac_case1.yaml
```

The second command starts the full budget of 50,000 Adam steps followed by
L-BFGS with a limit of 5,000 iterations. Device selection prefers CUDA, then
Apple MPS, then CPU. Use `--device cpu`, `--device cuda` or `--device mps` to override it.

Each run writes `model.pt`, `config.json`, `history.json` and `metrics.json`
under `outputs/<experiment>/`. Use a distinct `--output-dir` to keep earlier
results. A checkpoint warm-starts model weights and compatible adaptive
weights. Optimizer state and step counts start fresh.

```bash
python run.py --config configs/benchmarks/ac_case1.yaml \
  --checkpoint outputs/ac_case1/model.pt --output-dir outputs/ac_warm
```

## Reference solutions

The repository distributes [generators](../matlab/generate_reference/README.md).
In MATLAB, with Chebfun on the path, run the following from the repository root.

```matlab
cd matlab/generate_reference
generate_all
```

The six numerical 1D benchmarks and the BZ extension write local files in
[data/reference](../data/reference/README.md). Linear advection uses its analytic
solution and can be evaluated immediately.

```bash
python run.py --config configs/benchmarks/linear_advection.yaml --smoke --evaluate \
  --device cpu --output-dir outputs/advection_smoke
```

Use `--evaluate` to compute errors after training. With a matching checkpoint
and reference, skip optimization as follows. Keep the evaluation output
separate to protect the original training history and checkpoint.

```bash
python run.py --config configs/benchmarks/ac_case1.yaml --evaluate --evaluate-only \
  --checkpoint outputs/ac_case1/model.pt --output-dir outputs/ac_eval
```

Evaluation writes `prediction.npy` and relative errors in `metrics.json`.
The provided 2D runs instead write `prediction_2d.npz` at five times.
Adjust spatial resolution with `--grid-size`. Smoke runs check the pipeline
and are too short to measure benchmark accuracy.

## Experiment matrices

Preview the run names and counts first. Remove `--dry-run` to train or replace
it with `--smoke` to exercise each variant briefly.

```bash
python scripts/run_matrix.py ablation --config configs/benchmarks/ac_case1.yaml --dry-run
python scripts/run_matrix.py sweep --config configs/benchmarks/linear_advection.yaml --dry-run
python scripts/run_matrix.py sensitivity --config configs/benchmarks/ac_case1.yaml --dry-run
python scripts/run_matrix.py comparison --config configs/benchmarks/ac_case1.yaml --dry-run
```

- **Ablation** varies periodic enforcement, initial conditions and self-adaptive
  weighting. IC1 and IC2 use decay rates of 1 and 0.1. Mini-batch configurations
  also include full-batch variants.
- **Sweep** combines the configured parameter values and repetitions.
- **Sensitivity** varies the number of Fourier modes.
- **Comparison** runs HC-PINN, Causal PINN and enhanced RBA.

The matrix runner saves training outputs under `outputs/<mode>/`. It does
not automatically evaluate checkpoints. Once the required runs and predictions
exist, `python scripts/build_paper_artifacts.py` collects available inputs using
[the manifest](../configs/paper_artifacts.yaml) and lists gaps in
`paper_artifacts/missing.txt`.

## Documentation figures

The [animation](assets/fields.gif) plays each benchmark over its own time interval.
These are solutions of the equations, not predictions from trained PINNs.

- Linear advection uses the analytic solution at speed 60, from t = 0 to 1.
- Nonlinear Schrödinger shows the wave magnitude from the MATLAB solver, from
  t = 0 to 2. The banner uses the same profiles.
- 2D Allen–Cahn evolves the [periodic initial field](../configs/supplementary/ac_2d.yaml)
  from t = 0 to 1. The figure script uses Strang splitting with Fourier diffusion
  and an analytic reaction step on a 192 × 192 grid with 100 time steps.

The [static view](assets/fields.png) shows the first two fields over space and
time and the third at t = 0.

To generate just the required reference, run in MATLAB from the repository root.

```matlab
addpath('matlab/generate_reference')
generate_nonlinear_schrodinger('data/reference')
```

Then run `python scripts/build_readme_figures.py` in the installed environment.
The [script](../scripts/build_readme_figures.py) also accepts an alternate
path to the generated MAT file as its only argument.
