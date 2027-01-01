"""Score-level fusion of biometric matchers, evaluated with FMR, FNMR and EER.

All scores are SIMULATED. The per-matcher error levels are illustrative."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

# approximate equal error rate of each simulated matcher
MATCHERS = {"fingerprint": 0.02, "face": 0.06, "voice": 0.10}


def simulate(n_genuine=5000, n_impostor=50000, seed=42):
    """Return (genuine, impostor) arrays of shape (samples, matchers)."""
    rng = np.random.default_rng(seed)
    sep = np.array([2 * norm.isf(e) for e in MATCHERS.values()])
    genuine = rng.normal(sep, 1, (n_genuine, len(sep)))
    impostor = rng.normal(0, 1, (n_impostor, len(sep)))
    return genuine, impostor


def error_rates(gen, imp, thresholds):
    """Accept when score >= threshold."""
    gen, imp = np.sort(gen), np.sort(imp)
    fnmr = np.searchsorted(gen, thresholds, "left") / len(gen)
    fmr = 1 - np.searchsorted(imp, thresholds, "left") / len(imp)
    return fmr, fnmr


def eer(gen, imp):
    t = np.linspace(min(gen.min(), imp.min()), max(gen.max(), imp.max()), 4000)
    fmr, fnmr = error_rates(gen, imp, t)
    i = np.argmin(np.abs(fmr - fnmr))
    return (fmr[i] + fnmr[i]) / 2


def fuse(gen, imp):
    """Fuse after z-normalising on a separate training set of impostors."""
    train_g, train_i = simulate(seed=7)
    mu, sd = train_i.mean(0), train_i.std(0)
    z = lambda s: (s - mu) / sd
    w = z(train_g).mean(0)
    w = w / w.sum()
    rules = {
        "sum": lambda s: z(s).mean(1),
        "max": lambda s: z(s).max(1),
        "min": lambda s: z(s).min(1),
        "weighted": lambda s: z(s) @ w,
    }
    return {k: (f(gen), f(imp)) for k, f in rules.items()}


def main():
    gen, imp = simulate()
    systems = {name: (gen[:, i], imp[:, i]) for i, name in enumerate(MATCHERS)}
    systems.update({f"fusion: {k}": v for k, v in fuse(gen, imp).items()})
    plt.figure(figsize=(7, 5.5))
    print(f"{'system':<18}{'EER':>8}")
    for name, (g, i) in systems.items():
        print(f"{name:<18}{eer(g, i):>8.2%}")
        t = np.linspace(min(g.min(), i.min()), max(g.max(), i.max()), 2000)
        fmr, fnmr = error_rates(g, i, t)
        plt.plot(fmr, fnmr, "--" if name in MATCHERS else "-", label=name)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlim(1e-4, 1)
    plt.ylim(1e-4, 1)
    plt.xlabel("False match rate")
    plt.ylabel("False non-match rate")
    plt.title("Error trade-off (simulated scores)")
    plt.legend()
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig("det_curve.png", dpi=120)


if __name__ == "__main__":
    main()
