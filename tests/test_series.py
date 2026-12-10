import numpy as np
import torch

from diagnostics.series import MODELS, RateGRU, standardize


def test_scaler_does_not_fit_validation_or_test():
    x = np.arange(1.0, 101.0)
    z, mean, sd = standardize(x, 70)
    x[70:] = 9000
    z2, mean2, sd2 = standardize(x, 70)
    assert mean == mean2 and sd == sd2
    np.testing.assert_equal(z[:70], z2[:70])
    assert z2[70] > 100


def test_residual_models_start_from_naive_and_all_shapes_match():
    batch = torch.randn(3, 20, 1)
    for name in MODELS:
        out = RateGRU(name)(batch)
        assert out.shape == (3,)
        if name != "GRU":
            torch.testing.assert_close(out, batch[:, -1, 0])
