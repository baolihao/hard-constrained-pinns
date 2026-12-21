# Initial and boundary conditions

Start with a copy of a [benchmark](../configs/benchmarks). Give it a new
`name` so the output directory stays separate. If the physical problem changes,
remove the old `reference` entry or supply a matching solution.

## Choose a constraint

The paper configurations use `method.hard_initial`, `method.hard_periodic`
and, for the older Dirichlet format, `method.hard_dirichlet`. An explicit
`constraints` block takes precedence. Specify the initial condition and each
axis together. The equation still defines the initial profile.

For [Allen–Cahn Case I](../configs/benchmarks/ac_case1.yaml), this sets the
left value and the right outward derivative. Both agree with the prescribed
initial profile at the endpoints.

```yaml
constraints:
  initial: {enforcement: hard}
  x:
    type: separated
    lower: {kind: dirichlet, value: -1.0}
    upper: {kind: neumann, value: -2.0}
```

- `hard` is the default. To penalize a side in the loss, set `enforcement: soft` on that side.
- Robin data specify `alpha * u + beta * ∂u/∂n = value`. The outward derivative
  is `-u_x` on the left and `+u_x` on the right. The same convention applies to y.
- For 2D rectangles, set `x` and `y` independently. For example, in the
  [mixed example](../configs/supplementary/ac_2d_mixed.yaml), replace the
  entire x block with `x: {type: periodic, enforcement: hard}` to make x periodic.
  Hard periodicity uses Fourier features. Soft periodicity penalizes differences
  in values and first derivatives across opposite sides.
- Hard data must agree where they meet. Model construction checks sampled
  initial traces, corner conditions and boundary profiles along a periodic axis.
  Check that the initial profile itself has the periodicity your PDE requires.

## Systems

A single condition applies to all outputs by default. A list assigns operators
by zero-based output index. Use each index at most once per side. The
[Gray–Scott example](../configs/supplementary/gray_scott_mixed.yaml) uses
the following block.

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

For Cahn–Hilliard, index 0 selects the physical solution and index 1 selects
the chemical potential. The hard initial profile only applies to the physical
solution.

## Custom profiles and nonlinear operators

Register callbacks in the Python process that builds the model. A profile
returns a tensor with the same shape as `t`. Use differentiable PyTorch
operations and allow `y=None` in 1D. This example makes the right Dirichlet
value vary in time while keeping it compatible at the initial instant.

```python
from dataclasses import replace

import torch

from hcpinns.config import load_config
from hcpinns.constraints import register_boundary_profile
from hcpinns.models import build_model

def ramp(config, t, x, y):
    return -1 + 0.25 * (t - config.domain.t_min)

register_boundary_profile("ramp", ramp)
cfg = load_config("configs/supplementary/ac_dirichlet.yaml")
bc = cfg.resolved_constraints
right = replace(bc.x.upper[0], value="ramp")
cfg = replace(cfg, constraints=replace(bc, x=replace(bc.x, upper=(right,))))
model = build_model(cfg, torch.device("cpu"))
```

In YAML, set `value: ramp` after registering the profile in your entry point.
For nonlinear conditions use `kind: nonlinear`, `enforcement: soft` and the
registered `operator` name. For example, the built-in `cubic_robin` evaluates
`alpha * u³ + beta * ∂u/∂n`. Training subtracts the configured target. A custom
operator should also return the left-hand side, as in this example.

```python
from hcpinns.constraints import register_nonlinear_boundary_operator

def quadratic_flux(config, boundary, u, du_dn, t, x, y):
    return du_dn + u.square()

register_nonlinear_boundary_operator("quadratic_flux", quadratic_flux)
```

See [curved domains](geometry.md) for the corresponding surface configuration.
