# Curved domains

Use the [circle example](../configs/supplementary/ac_2d_circle.yaml) as a
starting point. The rectangular domain bounds enclose the geometry. The
physical boundary is defined by `surface`.

```yaml
geometry: {kind: circle, center_x: 0.0, center_y: 0.0, radius: 0.9}
constraints:
  initial: {enforcement: soft}
  x: {type: none}
  y: {type: none}
  surface:
    - {kind: dirichlet, enforcement: hard, value: 0.0}
```

For an ellipse, change the geometry to
`{kind: ellipse, radius_x: 0.8, radius_y: 0.5}`.
Interior and initial samples come from rejection sampling inside the bounding
box. Circle and ellipse boundary samples use uniform angles. Predictions on
the rectangular output grid are masked with `NaN` outside the domain.

## Enforcement

A hard Dirichlet condition multiplies the network correction by a function
that vanishes on the surface. Its target profile must also be defined
throughout the interior. A hard initial condition adds a time factor and
requires the initial trace to match the surface target at the starting time.
The circle example uses a soft initial condition because the Allen–Cahn
initial profile generally has nonzero values on the circle.

Neumann, Robin and [nonlinear conditions](../configs/supplementary/ac_2d_circle_nonlinear.yaml)
require explicit `enforcement: soft`. The outward normal points opposite to
the gradient of the positive-inside function.

## Custom implicit domains

Provide a differentiable function with positive values inside, zero on the
boundary and negative values outside. For flux conditions the boundary
gradient must be nonzero. The sampler must return a NumPy array of shape
`(count, 2)` in the same coordinate system. This example cuts a hole out of a disk.

```python
from dataclasses import replace

import numpy as np
import torch

from hcpinns.config import GeometryConfig, load_config
from hcpinns.geometry import r_difference, register_implicit_geometry
from hcpinns.models import build_model
from hcpinns.sampling import sample_training_points

def annulus(config, x, y):
    r2 = x.square() + y.square()
    return r_difference(0.9**2 - r2, 0.3**2 - r2)

def sample_rings(config, count, rng):
    radius = rng.choice([0.3, 0.9], size=count, p=[0.25, 0.75])
    theta = rng.uniform(0, 2 * np.pi, count)
    return np.column_stack((radius * np.cos(theta), radius * np.sin(theta)))

register_implicit_geometry("annulus", annulus, sample_rings)
circle = load_config("configs/supplementary/ac_2d_circle.yaml")
cfg = replace(circle, name="ac_annulus", geometry=GeometryConfig(kind="custom", profile="annulus"))
cfg.validate()
model = build_model(cfg, torch.device("cpu"))
points = sample_training_points(cfg, interior_count=64)
```

The same registration enables `geometry: {kind: custom, profile: annulus}`
in YAML loaded by that Python process. The [geometry module](../src/hcpinns/geometry.py)
also provides `r_union` and `r_intersection`. Sample only the exposed boundary of
the combined region. Model construction checks a sample against the zero set.
