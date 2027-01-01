# Multimodal Biometric Score Fusion

A reproducible Python simulation of score-level fusion across three illustrative biometric matchers:
fingerprint, face and voice.

The project compares sum, max, min and weighted fusion and evaluates false match rate (FMR),
false non-match rate (FNMR), and equal error rate (EER).

> **Research integrity:** all scores are synthetic Gaussian samples. The matchers are independent
> by construction. These results are not measurements of real biometric devices, do not validate
> a real-world security system, and must not be interpreted as operational accuracy.

## What the code demonstrates

- Reproducible synthetic genuine/impostor score generation.
- A clearly stated accept-if-score-is-at-least-threshold decision rule.
- FMR/FNMR calculation and a sampled-threshold EER estimate.
- Impostor z-normalisation and four score-fusion rules.
- A DET-style error trade-off plot.

## Requirements and setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the experiment

```bash
python fusion.py
```

The script prints EER estimates and writes `det_curve.png` in the current directory.

## Run tests

```bash
python -m pip install pytest
python -m pytest -q
```

## Method notes and limitations

- The synthetic distributions are generated independently; real biometric scores may be correlated.
- Matcher separation parameters are illustrative assumptions, not values measured from a dataset.
- Fusion weights are estimated from a separate, fixed synthetic training simulation.
- EER is approximated on a finite threshold grid, so it is an estimate rather than an exact analytical value.
- No real fingerprint, face, or voice samples are stored or processed.
- This is an educational/research demonstration only, not an identity-verification product.

## Reference

The project is motivated by the overview paper *Analysis of Biometric Multimodal Biometrics Mechanism*
(Sheikh Ovais and Tejbir Singh, IJPREMS, 2022). This Python simulation was written separately and
should not be mistaken for a reproduction of experimental results from that paper.
