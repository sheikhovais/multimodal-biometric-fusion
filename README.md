# Multimodal Biometric Score Fusion

Simulation based on *Analysis of Biometric Multimodal Biometrics Mechanism*
(Sheikh Ovais, Tejbir Singh, IJPREMS 2(12), 2022, [DOI](https://doi.org/10.58257/IJPREMS30507)).

Compares fingerprint, face and voice matchers with sum, max, min and weighted score-level fusion,
using false match rate, false non-match rate and equal error rate (EER).

![Error trade-off](det_curve.png)

## Run
    pip install -r requirements.txt
    python fusion.py
    pip install pytest && pytest

## Important
All scores are simulated, with the matchers assumed independent. The results illustrate how fusion
behaves and are not measurements of real biometric systems. The paper is an overview; this code was
written afterwards.
