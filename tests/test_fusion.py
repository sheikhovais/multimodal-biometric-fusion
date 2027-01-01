import numpy as np
from fusion import error_rates, eer, fuse, simulate


def test_error_rates():
    fmr, fnmr = error_rates(np.array([2., 3.]), np.array([0., 1.]), np.array([1.5]))
    assert fmr[0] == 0 and fnmr[0] == 0


def test_weighted_fusion_beats_best_single():
    g, i = simulate()
    assert eer(*fuse(g, i)["weighted"]) < min(eer(g[:, k], i[:, k]) for k in range(3))
