# Try a hard initial condition in Colab

Open a [new Colab notebook](https://colab.research.google.com/#create=true) with a CPU runtime.
Run these two cells in order. The first installs the package from GitHub.

```python
!git clone --depth 1 https://github.com/baolihao/hard-constrained-pinns.git
%cd hard-constrained-pinns
%pip install -q .
```

The second builds two Allen–Cahn models with identical random weights.
Only the treatment of the initial condition changes.

```python
from dataclasses import replace

import matplotlib.pyplot as plt
import torch

from hcpinns.config import load_config
from hcpinns.equations import initial_condition
from hcpinns.models import build_model

cfg = load_config("configs/benchmarks/ac_case1.yaml")
soft = replace(cfg, method=replace(cfg.method, hard_initial=False))
x = torch.linspace(-1, 1, 401)[:, None]
t = torch.zeros_like(x)
target = initial_condition(cfg, x)

with torch.no_grad():
    hard_u = build_model(cfg, torch.device("cpu"))(t, x)
    soft_u = build_model(soft, torch.device("cpu"))(t, x)
torch.testing.assert_close(hard_u, target)

plt.figure(figsize=(8, 3.6))
plt.plot(x, target, lw=4, color="#11335b", label="Given initial profile")
plt.plot(x, hard_u, "--", lw=2, color="#43d8b5", label="Hard IC")
plt.plot(x, soft_u, color="#c74b23", label="Soft IC")
plt.title("Allen–Cahn at t = 0, before training")
plt.xlabel("x")
plt.ylabel("u")
plt.legend()
plt.show()
```

The dashed curve overlaps the prescribed profile. The soft model needs training
to fit that profile. Change the seed in both models to see which curve moves.
This check only concerns the initial instant. To train on the PDE, follow the
[run guide](reproduction.md).
