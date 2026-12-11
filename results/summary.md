# Detect-then-mitigate results

Seed 2026. Noise: kTB at 290 K over 1 MHz. Satellite position uniform over 10-170 deg per trial.
Assumptions: benign C/N0 uncertainty sigma = 2.0 dB; antenna phase calibration error sigma = 5.0 deg; one decision per 112-bit block.

## Thresholds (set on 2000 benign runs for a 1% false-alarm target)
- Detector A alarms when C/N0 is more than 5.17 dB above or below the value expected for the satellite position.
- Detector B alarms when the inter-antenna phase is more than 13.45 deg from the expected phase.

## False alarms on 2000 separate benign runs
- Detector A: 22/2000 (1.1%)
- Detector B: 17/2000 (0.8%)
- MVDR on benign runs: mean BER 0.00% (no attack present)

## Detection rate vs. spoofer power advantage (1000 attack runs each)
| Power advantage (dB) | Detector A | Detector B |
|---|---|---|
| -9.00 | 16/1000 (1.6%) | 292/1000 (29.2%) |
| -6.00 | 34/1000 (3.4%) | 514/1000 (51.4%) |
| -3.00 | 70/1000 (7.0%) | 736/1000 (73.6%) |
| +0.00 | 287/1000 (28.7%) | 845/1000 (84.5%) |
| +1.16 | 501/1000 (50.1%) | 832/1000 (83.2%) |
| +3.00 | 957/1000 (95.7%) | 875/1000 (87.5%) |
| +6.00 | 1000/1000 (100.0%) | 900/1000 (90.0%) |
| +9.00 | 1000/1000 (100.0%) | 899/1000 (89.9%) |
| +12.00 | 1000/1000 (100.0%) | 907/1000 (90.7%) |

## ROC area under the curve
| Spoofer | Detector A | Detector B |
|---|---|---|
| -3 dB | 0.845 | 0.918 |
| +0 dB | 0.963 | 0.961 |
| +6 dB | 1.000 | 0.968 |

## Geometry: spoofer +6 dB
(4000 runs with the satellite within 30 deg of the spoofer's angle)
- Within 7 deg: Detector B 81/906 (8.9%) detected; MVDR BER 23.28%
- Beyond 7 deg: Detector B 2808/3094 (90.8%) detected; MVDR BER 1.29%
- Detector A over the same runs: 4000/4000 (100.0%) detected (power-based, geometry-independent)
- Jammer runs flagged by Detector A through a C/N0 DROP: 1000/1000

## Team scenarios: detection, then mitigation (mean BER %)
| Scenario | Detector A alarms | Detector B alarms | BER 1 antenna | BER delay-and-sum | BER MVDR | BER MVDR when B missed |
|---|---|---|---|---|---|---|
| Spoofer +1.16 dB (team) | 536/1000 (53.6%) | 862/1000 (86.2%) | 19.80 | 6.53 | 1.48 | 10.07 |
| Jammer (team track, J/S 30-35 dB) | 1000/1000 (100.0%) | 917/1000 (91.7%) | 43.54 | 37.79 | 1.80 | 20.91 |

## Sensitivity to the assumptions (threshold re-set to 1% false alarms each time)
| Detector | Assumption | Value | Spoofer (dB) | Detected |
|---|---|---|---|---|
| A | sigma_gain_db | 0.5 | +1.16 | 1000/1000 (100.0%) |
| A | sigma_gain_db | 0.5 | +6.00 | 1000/1000 (100.0%) |
| A | sigma_gain_db | 1.0 | +1.16 | 1000/1000 (100.0%) |
| A | sigma_gain_db | 1.0 | +6.00 | 1000/1000 (100.0%) |
| A | sigma_gain_db | 2.0 | +1.16 | 537/1000 (53.7%) |
| A | sigma_gain_db | 2.0 | +6.00 | 1000/1000 (100.0%) |
| A | sigma_gain_db | 3.0 | +1.16 | 66/1000 (6.6%) |
| A | sigma_gain_db | 3.0 | +6.00 | 813/1000 (81.3%) |
| B | sigma_phase_deg | 2.0 | +1.16 | 946/1000 (94.6%) |
| B | sigma_phase_deg | 2.0 | +6.00 | 957/1000 (95.7%) |
| B | sigma_phase_deg | 5.0 | +1.16 | 854/1000 (85.4%) |
| B | sigma_phase_deg | 5.0 | +6.00 | 906/1000 (90.6%) |
| B | sigma_phase_deg | 10.0 | +1.16 | 696/1000 (69.6%) |
| B | sigma_phase_deg | 10.0 | +6.00 | 789/1000 (78.9%) |
| B | sigma_phase_deg | 20.0 | +1.16 | 374/1000 (37.4%) |
| B | sigma_phase_deg | 20.0 | +6.00 | 519/1000 (51.9%) |

## Computation per 2.24 ms block (NumPy, one CPU core; machine-dependent)
- Detector A: 38 us; Detector B: 17 us; MVDR: 101 us

Run time: 19 s
