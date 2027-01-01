"""Score-level fusion of biometric matchers, evaluated with FMR, FNMR and EER.

All scores are simulated. The per-matcher error levels are illustrative.
This module is an educational experiment, not a deployable biometric system.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

# Approximate equal error rates used only to parameterise synthetic distributions.
MATCHERS = {"fingerprint": 0.02, "face": 0.06, "voice": 0.10}


def simulate(n_genuine=5000, n_impostor=50000, seed=42):
    """Return reproducible (genuine, impostor) score arrays.

    Each array has shape (number_of_samples, number_of_matchers). Synthetic
    matcher scores are independent Gaussian variables by construction.
    """
    if n_genuine < 1 or n_impostor < 1:
        raise ValueError("n_genuine and n_impostor must both be positive")
    rng = np.random.default_rng(seed)
    sep = np.array([2 * norm.isf(e) for e in MATCHERS.values()])
    genuine = rng.normal(sep, 1, (n_genuine, len(sep)))
    impostor = rng.normal(0, 1, (n_impostor, len(sep)))
    return genuine, impostor


def _validate_scores(gen, imp):
    gen = np.asarray(gen, dtype=float).ravel()
    imp = np.asarray(imp, dtype=float).ravel()
    if gen.size == 0 or imp.size == 0:
        raise ValueError("genuine and impostor score arrays must be non-empty")
    if not np.isfinite(gen).all() or not np.isfinite(imp).all():
        raise ValueError("scores must contain only finite values")
    return gen, imp


def error_rates(gen, imp, thresholds):
    """Return (FMR, FNMR) for a rule that accepts scores >= threshold."""
    gen, imp = _validate_scores(gen, imp)
    thresholds = np.asarray(thresholds, dtype=float)
    if not np.isfinite(thresholds).all():
        raise ValueError("thresholds must contain only finite values")
    gen_sorted, imp_sorted = np.sort(gen), np.sort(imp)
    fnmr = np.searchsorted(gen_sorted, thresholds, side="left") / gen_sorted.size
    fmr = 1 - np.searchsorted(imp_sorted, thresholds, side="left") / imp_sorted.size
    return fmr, fnmr


def eer(gen, imp):
    """Estimate EER at the sampled threshold where FMR and FNMR are closest."""
    gen, imp = _validate_scores(gen, imp)
    thresholds = np.linspace(min(gen.min(), imp.min()), max(gen.max(), imp.max()), 4000)
    fmr, fnmr = error_rates(gen, imp, thresholds)
    index = np.argmin(np.abs(fmr - fnmr))
    return float((fmr[index] + fnmr[index]) / 2)


def fuse(gen, imp):
    """Fuse scores using impostor z-normalisation and fixed synthetic training data.

    The training simulation uses a separate fixed seed; it is not the evaluation
    sample passed to this function. Weights are derived from genuine-vs-impostor
    separation in that synthetic training set.
    """
    gen, imp = np.asarray(gen, dtype=float), np.asarray(imp, dtype=float)
    expected_matchers = len(MATCHERS)
    if gen.ndim != 2 or imp.ndim != 2 or gen.shape[1] != expected_matchers or imp.shape[1] != expected_matchers:
        raise ValueError(f"gen and imp must be 2-D arrays with {expected_matchers} matcher columns")
    if gen.shape[0] == 0 or imp.shape[0] == 0:
        raise ValueError("gen and imp must each contain at least one sample")
    if not np.isfinite(gen).all() or not np.isfinite(imp).all():
        raise ValueError("scores must contain only finite values")

    train_genuine, train_impostor = simulate(seed=7)
    mu = train_impostor.mean(axis=0)
    sd = train_impostor.std(axis=0)
    if np.any(sd == 0):
        raise ValueError("cannot z-normalise a matcher with zero impostor variance")

    def z(scores):
        return (scores - mu) / sd

    weights = z(train_genuine).mean(axis=0)
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("training data produced invalid fusion weights")
    weights = weights / weights.sum()
    rules = {
        "sum": lambda scores: z(scores).mean(axis=1),
        "max": lambda scores: z(scores).max(axis=1),
        "min": lambda scores: z(scores).min(axis=1),
        "weighted": lambda scores: z(scores) @ weights,
    }
    return {name: (combine(gen), combine(imp)) for name, combine in rules.items()}


def main():
    genuine, impostor = simulate()
    systems = {
        name: (genuine[:, index], impostor[:, index])
        for index, name in enumerate(MATCHERS)
    }
    systems.update({f"fusion: {name}": values for name, values in fuse(genuine, impostor).items()})

    plt.figure(figsize=(7, 5.5))
    print(f"{'system':<18}{'EER':>8}")
    for name, (g, i) in systems.items():
        print(f"{name:<18}{eer(g, i):>8.2%}")
        thresholds = np.linspace(min(g.min(), i.min()), max(g.max(), i.max()), 2000)
        fmr, fnmr = error_rates(g, i, thresholds)
        plt.plot(fmr, fnmr, "--" if name in MATCHERS else "-", label=name)

    plt.xscale("log")
    plt.yscale("log")
    plt.xlim(1e-4, 1)
    plt.ylim(1e-4, 1)
    plt.xlabel("False match rate")
    plt.ylabel("False non-match rate")
    plt.title("Error trade-off (simulated scores)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("det_curve.png", dpi=120)


if __name__ == "__main__":
    main()
