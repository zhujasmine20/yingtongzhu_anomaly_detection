# FEMTO Silver anomaly detection pilot

This archive contains the runnable pilot and its two result tables. It uses the project Silver store and its existing events.csv. The source data are required to rerun the benchmark.

## Reproduction

Use Python 3.9+ with NumPy, pandas, PyArrow, scikit-learn and PyTorch. The pilot ran with NumPy 1.24.3, PyArrow 11.0.0 and PyTorch 2.0.1.

```bash
python pilot.py --silver /path/to/silver --output ./pilot_results
```

Silver must contain events.csv and store/device=femto_bX_Y/date=YYYY-MM-DD/*.parquet. The pilot verifies that each included bearing's files have both vibration channels, 2560 samples per channel and a contiguous ten-second burst schedule. It also verifies that each reference-event start and end maps to an available burst.

## Evaluation

Six bearing holdouts. The held-out bearing supplies its first ~5% only for its feature-level reference. For the other bearings, the ~5–10% slices fit the models and the ~10–15% slices calibrate the scores and thresholds. The held-out test starts after ~15%. A 99th-percentile threshold and three consecutive exceedances define the alarm state. A new episode is a transition from an inactive to an active alarm. Windows and alarms use current and preceding data.

Each row of pilot_by_bearing.csv reports one configuration on one held-out run. In the summary, macro AP and AUROC are unweighted means across six bearing runs. The pre-event flag rate pools active alarm windows before the reference onset. The pre-event episode count counts alarm starts before onset. Event coverage is the number of runs with an active alarm during the reference interval. Delay is the time from reference onset to the first active alarm during the interval, so pre-existing alarms yield zero. The median delay includes detected runs only. Signed first alarm time in the per-bearing CSV is relative to the reference onset.

The project reference onset is a three-sigma RMS heuristic, which can favor RMS-based scores. Pre-event alarm activity is an evaluation proxy and can include real early changes. Most of the standalone RMS pre-event alarm duration came from b2_1 (727 of its 739 pre-event test bursts). RMS HI + TFAD retained coverage while reducing flagged time and increasing episode count. These data do not identify the physically correct onset or establish an operational winner.

The four model prototypes implement selected ideas from the named papers. They use common burst features and do not reproduce the complete original architectures or inference procedures. The pilot does not run the original Anomaly Transformer or CATCH.
