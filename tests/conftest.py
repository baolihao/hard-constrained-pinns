from __future__ import annotations

from collections.abc import Iterator

import pytest

# torch is imported lazily inside the fixture so that the configuration-only
# suites (test_configs, test_repo_hygiene, test_experiments) still collect and
# run in an environment without torch installed.

# Seeds used to build independent network initialisations in exactness tests.
# ``build_model`` reseeds from ``config.seed``, so varying the seed is what makes
# a "random network" test random; a single fixed initialisation can pass by luck.
NETWORK_SEEDS = (0, 1, 7, 1234, 20260803)

# Target for |B[u] - g| and |u(t_min) - u_0| under the hard-constraint transform.
# Achievable only in float64: the constraint algebra is exact, but evaluating it
# in float32 through a seven-layer tanh network with sixteen Fourier modes leaves
# a round-off floor near 2e-5, which is too coarse to distinguish an exact
# construction from one carrying a real error.
EXACTNESS_TOLERANCE = 1e-6


@pytest.fixture
def float64_default() -> Iterator[None]:
    """Run a test in float64 so exactness is measured, not float32 round-off.

    Only for tests that build a model and evaluate it directly. Tests that go
    through ``Trainer`` must stay in the default dtype, because ``training._tensor``
    materialises sample points as float32 and would raise on a float64 model.
    """
    import torch

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)
