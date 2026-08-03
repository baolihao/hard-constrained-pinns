# Migration status

The published paper is the source of truth for equations, domains, parameters,
sampling budgets, and optimizer budgets.

## Included in the new implementation

- Paper Sections 4.2.1-4.7: two Allen-Cahn cases, Kuramoto-Sivashinsky,
  Cahn-Hilliard, Gray-Scott, nonlinear Schrodinger, and linear advection.
- Paper Section 4.10: the one-dimensional non-homogeneous Dirichlet
  Allen-Cahn configuration and hard lift.
- Paper Section 4.9: two-dimensional Allen-Cahn and Fourier-mode sensitivity.
- The full PBC/IC/SA ablation grid, the Section 4.7 four-speed/ten-repetition
  sweep, and HCPINN/Causal/RBA comparison runners.
- BZ as an explicitly labelled three-component extension with a canonical
  Chebfun generator and YAML configuration.
- Checkpoint resume/evaluation and manifest-driven Tables 1-8/Figures 1-11.
- One YAML-driven runner, shared model/training code, deterministic LHS sampling,
  reference-data schema normalization, and provenance checks.

## Removed legacy material

- All 92 output-heavy notebooks, including the two `Untitled` notebooks.
- All committed `.mat`, `.npy`, and `.pt` artifacts.
- The duplicate, parameter-inconsistent `Chebfun_Code/` scripts.

The paper-aligned sources in `matlab/generate_reference/` replace the old MATLAB
scripts. Generated data and training outputs are ignored by Git.

## Remaining publication decisions

- Run the full training matrices and independent Chebfun convergence checks;
  smoke tests verify code paths, not numerical reproduction of paper tables.
- Confirm the editable artifact manifest against the authors' final desired
  table/figure filenames before publication.

The code is licensed under BSD-3-Clause and tested by GitHub Actions on Python
3.10 and 3.12. No demo notebooks are included: the CLI examples in the README
are the maintained teaching interface and avoid duplicated executable code.

## Reference-data policy

No reference arrays are distributed. Paper-facing metrics use locally generated
files under `data/reference/`; the loader requires the canonical schema and checks
the saved equation, section, parameters, component count, and domain bounds.
