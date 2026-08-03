from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from hcpinns.config import load_config
from hcpinns.data import analytic_reference, load_reference


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "benchmarks"


def test_reference_data_are_generated_not_committed() -> None:
    assert not list((ROOT / "data" / "reference").glob("*.mat"))
    config = load_config(CONFIG_DIR / "ac_case1.yaml")
    with pytest.raises(FileNotFoundError, match="generate"):
        load_reference(config, ROOT)


def test_linear_advection_reference_is_analytic() -> None:
    config = load_config(CONFIG_DIR / "linear_advection.yaml")
    reference = analytic_reference(config)
    assert reference is not None
    assert reference.verified
    assert reference.values.shape == (501, 101, 1)


def test_verified_reference_requires_matching_metadata(tmp_path: Path) -> None:
    config = load_config(CONFIG_DIR / "ac_case1.yaml")
    assert config.reference is not None
    verified_reference = replace(
        config.reference,
        path="verified.mat",
        status="verified",
    )
    config = replace(config, reference=verified_reference)
    x = np.linspace(-1.0, 1.0, 201)
    t = np.linspace(0.0, 1.0, 101)
    metadata = {
        "equation": "allen_cahn",
        "paper_section": "4.2.1",
        "gamma1": 1e-3,
        "gamma2": 5.0,
    }
    savemat(
        tmp_path / "verified.mat",
        {"x": x, "t": t, "solution": np.zeros((201, 101)), "metadata": metadata},
    )
    reference = load_reference(config, tmp_path)
    assert reference.verified

    metadata["gamma1"] = 1e-4
    savemat(
        tmp_path / "verified.mat",
        {"x": x, "t": t, "solution": np.zeros((201, 101)), "metadata": metadata},
    )
    with pytest.raises(ValueError, match="gamma1"):
        load_reference(config, tmp_path)
