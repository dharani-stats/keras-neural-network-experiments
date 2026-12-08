"""Lightweight checks that need numpy only (no TensorFlow)."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "run_experiments", Path(__file__).resolve().parents[1] / "scripts" / "run_experiments.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_regression_data_shapes_and_split():
    (Xtr, ytr), (Xva, yva), (Xte, yte) = mod.make_regression_data(seed=1)
    assert Xtr.shape == (4000, 3) and Xva.shape == (500, 3) and Xte.shape == (500, 3)
    assert np.all(np.abs(Xtr) <= 2)


def test_noise_floor_is_about_sigma():
    # The residual of the true function should have SD close to the noise SD (0.1).
    (X, y), _, _ = mod.make_regression_data(seed=2)
    f = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + 0.3 * X[:, 2]
    assert abs(np.std(y - f) - 0.1) < 0.01


def test_seed_reproducibility():
    a = mod.make_regression_data(seed=3)[0][0]
    b = mod.make_regression_data(seed=3)[0][0]
    assert np.array_equal(a, b)
