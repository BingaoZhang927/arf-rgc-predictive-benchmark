# Data dictionary

## Units and conventions

- `frequency_mhz`: ultrasound carrier frequency, MHz.
- `isppa_W_cm2`: spatial-peak pulse-average intensity, W/cm2.
- `menz_response`: experimental value on the published response scale.
- `menz_sem`: published standard error of the mean.
- Spike-count quantities: active-window spikes per neuron/trial.
- Predictive variances and intervals: published response scale after observation mapping.

## Inputs

### `data/Menz_2019_Figure5c.csv`

- `displacement_um`: tissue displacement, micrometres.
- `firing_rate_hz`: reported population firing rate, Hz.

### `data/Menz_2019_Figure7c.csv`

- `frequency_mhz`: carrier frequency.
- `isppa_W_cm2`: acoustic intensity.
- `response`: published mean response.
- `sem`: published SEM.

## Figure 2 association

- `model_curve.csv`: normalized observed and fitted responses at observed displacements.
- `fit_curve.csv`: dense fitted curve used for plotting.
- `metrics.json`: fitted parameters, R-squared, scope statement, and provenance.

The Figure 2 normalization is an independent shape-association analysis and is not the shared-scale LOFO assessment.

## Nested LOFO

`lofo_predictions.csv` contains one row per held-out frequency/intensity observation. Important fields are:

- `held_out_frequency_mhz`: frequency excluded from model selection and fitting.
- `training_frequency_mhz`: semicolon-separated training frequencies.
- `selected_candidate_id`: candidate selected from training frequencies only.
- `threshold_*`, `synaptic_*`, `shared_ou_std`, `k_*`: selected parameters.
- `model_spike_count_mean`, `model_spike_count_se`: raw simulated mean and Monte Carlo SE.
- `predicted_response`: held-out response prediction after observation mapping.
- `predictive_variance`: total variance used in the Gaussian predictive score.
- `prediction_interval_lower_95`, `prediction_interval_upper_95`: nominal 95% prediction interval.
- `null_prediction`, `null_predictive_variance`: training-only intercept-null prediction.
- `held_out_nlpd`, `null_held_out_nlpd`, `q2_lofo`, `fold_rmse`, `fold_coverage_95`: fold summaries repeated on each row.

Other files:

- `fold_parameters.csv`: selected parameters and observation-map coefficients by fold.
- `full_calibration_predictions.csv`: all-frequency calibration; not held-out prediction.
- `nested_search_trace.csv`: deterministic block-coordinate search trace and training scores.
- `nested_validation_summary.json`: authoritative selection, LOFO, calibration, limitations, and provenance summary.

## Monte Carlo stability

- `s2_seed_stability.csv`: NLPD and RMSE for each independent simulation seed.
- `s2_pointwise_stability.csv`: pointwise mean, sample SD, minimum, and maximum across seeds.
- `s2_summary.json`: authoritative stability summary.

## K-like ablation

- `s3_predictions.csv`: selected K-ON and fixed-mapping K-OFF point predictions.
- `s3_nested_k_search_trace.csv`: exploratory K-parameter search scores.
- `s3_summary.json`: overall and frequency-resolved delta NLPD.

Positive `delta_nlpd_k_off_minus_k_on` means K-OFF has worse predictive density than K-ON under the same observation mapping.

## Mechanism comparison

- `mechanism_predictions.csv`: selected model, K-OFF, and K-OFF plus direct-current comparator predictions.
- `s4_summary.json`: overall and frequency-resolved NLPD and RMSE.

Positive `delta_nlpd_vs_primary` means an alternative is worse than the selected model under the fixed observation mapping.

## Exposure screening

- `s6_safety_report.json`: mechanical-index, duty-cycle scenario, and adiabatic temperature-rise screening estimates, with assumptions and limitations. These are contextual calculations, not safety certification.

## Aggregate

- `results/manuscript_numbers_nested_v1.json`: machine-readable aggregation of authoritative nested LOFO, Monte Carlo, ablation, and mechanism-comparison results used in the manuscript.
