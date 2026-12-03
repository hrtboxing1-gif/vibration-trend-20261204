# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/hrtboxing1-gif/vibration-trend-20261204/rank.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/hrtboxing1-gif/vibration-trend-20261204/reward.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify an irregularly sampled vibration series and estimate when its
trend started. Pure Python 3.13 standard library, no dependencies.

## What it does

Given one JSON line with `timestamps` (days, strictly increasing) and
`values` (positive amplitudes), it outputs exactly

```json
{"label": "sustained_rise", "onset_time": 41.2722}
```

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. `onset_time` is `null` for `no_change` and
`insufficient_data`.

## How it works

All analysis happens in log10 space, because the regimes in this data are
multiplicative (a step is a ×2 jump, a rise is an exponential ramp):

1. **Floor split** — readings fall into two clusters: a near-constant low
   floor from inactive periods and the active baseline. The split is found
   from the largest value gaps and accepted only when the lower cluster is
   clearly separated (≥20× below the active median, or interleaved with the
   active readings). Floor readings are excluded from the trend analysis.
2. **Insufficient-data rules** — fewer than 15 active readings, an active
   span under 14 days, or a clear upward departure only at the very end
   (2–5 elevated tail readings within 7 days of the last active reading).
3. **Glitch removal** — an isolated reading >0.45 dex from its neighbours'
   median is dropped (it is not a trend).
4. **Spike test** — a large excursion that later recovers (peak minus end
   ≥0.10 dex, end below 60% of the peak) is `spike_recovery`, with the
   onset walked back to where the readings first left the baseline.
5. **Step test** — adjacent 6-reading window jumps, validated by sustained
   post-step medians out to 60 readings later (this rejects the recurring
   operating levels, which return to the low level). Onset is walked back
   to the last reading at the old level.
6. **Rise test** — an 18-day local-slope trigger with a jump guard, refined
   by a local-threshold crossing; a flat-then-linear piecewise scan as a
   fallback. A validated change is `sustained_rise` when the post-onset
   segment keeps climbing, `step_stable` when it flattens.

## Run it

```sh
MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=output python3 main.py
```

The program reads one JSON line per file in the input directory and writes
the matching `.out` file to the output directory.

## Local results

- Kit dev examples: **8/8 pass** with the official reference checker
  (dev-4 onset exact, dev-7 onset exact).
- Synthetic stress test (31 generated cases: rises incl. two-stage,
  steps incl. small/ramp, spikes incl. partial recovery, no-change with
  drift/glitches/levels, insufficient-data rules A/B/C): **22/31**.
- 30,000-point series: ~0.3 s (limit 1.2 s per case).

## Bounty

https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

Referral code: `d5a50dzy`
