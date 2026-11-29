# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/airdropjepe45-svg/vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/airdropjepe45-svg/vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty "Vibration Trend Classification and Onset
Estimation". `main.py` (Python 3 standard library only) reads each `.in` file
from `MAKEFUN_INPUT_DIR` (default `/input`) — one JSON object with
`timestamps` and `values` — and writes the matching `.out` file to
`MAKEFUN_OUTPUT_DIR` (default `/output`) with `label` and `onset_time`.

## Approach

1. **Inactive readings** are separated with a two-cluster (Otsu) split on
   log-values, guarded so a genuine low baseline (pre-step level, the
   baseline around a spike, glitch clusters) is not mistaken for the floor;
   isolated dropouts are caught separately.
2. **Insufficient-data rules A and B** are applied on the active readings
   (fewer than 15 active readings; active span under 14 days).
3. **Isolated glitches** (single readings towering over both neighbours) are
   excluded from the trend analysis but still count as active readings.
4. The active series is binned (equal-count bins, medians in log space) and
   constant / step / rise / spike models are fit by weighted least squares.
   A departure must clear a noise-scaled effect bar (point noise from raw
   first differences) and explain the series substantially better than a
   constant. Recurring operating levels are rejected by regime checks.
5. **Onset** is refined on the raw readings (two-constant split for steps
   and spikes; constant-plus-line scan plus a walk-back to the baseline band
   for rises), then the confirmed-change counts and spans are required
   before a change is reported. A clear departure confined to the very end
   falls under rule C (`insufficient_data`).

The program is deterministic and runs in well under a second even on
30,000-reading inputs.
