# Minimal Dataset and Verification Code for the ARF--RGC Predictive Benchmark

## Overview

This repository accompanies the study *Shared-Scale Predictive Benchmarking of an Acoustic-Radiation-Force Model for Frequency-Dependent Retinal Ganglion Cell Responses*. It provides the processed numerical inputs, point-level model outputs, metadata, and source code required to verify the principal quantitative results reported in that study.

The package is intended as a focused verification archive. It does not reproduce the complete manuscript project and therefore excludes manuscript source files, rendered figures, historical analyses, temporary files, caches, and duplicate binary outputs. The included materials are sufficient to inspect the reported analyses and to reproduce the key summary metrics from the deposited outputs.

## Scope of the deposited materials

The archive supports verification of the following analyses:

- nested leave-one-frequency-out (LOFO) prediction of the published retinal ganglion cell response curves;
- Monte Carlo stability of the reported predictive scores;
- ablation of the phenomenological K-like inhibitory surrogate;
- comparison with the direct-current mechanism comparator;
- the displacement--response association reported in Figure 2; and
- exposure-screening calculations reported as contextual estimates.

The LOFO analysis evaluates cross-frequency mean-response prediction. The reported negative log predictive density and prediction-interval coverage are complementary diagnostics of probabilistic calibration. The K-like inhibitory branch is a phenomenological outward-current alternative and should not be interpreted as identification of a particular potassium channel.

## Repository structure

| Path | Contents and purpose |
| --- | --- |
| `data/` | Numerical inputs derived from the published Menz *et al.* response curves. |
| `results/nested_lofo/` | Point-level LOFO predictions, fold-specific parameters, search traces, and the nested-validation summary. |
| `results/monte_carlo_stability/` | Seed-level and pointwise stability analyses. |
| `results/k_like_ablation/` | Outputs from the K-like inhibitory-surrogate ablation. |
| `results/mechanism_comparison/` | Predictions and scores for the mechanism comparator. |
| `results/fig2_association/` | Source data, fitted curve, and numerical summary for the displacement--response association. |
| `results/exposure_screening/` | Machine-readable exposure-screening estimates. |
| `src/menz_core/` | Minimal model and analysis code needed to inspect or regenerate the deposited analyses. |
| `scripts/verify_results.py` | Stand-alone verification script for the principal reported numerical results. |
| `DATA_DICTIONARY.md` | Definitions, units, and interpretation of all deposited files and variables. |
| `SHA256SUMS.txt` | SHA-256 integrity manifest for the deposited files. |
| `requirements.txt`, `pyproject.toml` | Python dependency and package metadata. |

## Data provenance

`data/Menz_2019_Figure5c.csv` and `data/Menz_2019_Figure7c.csv` contain the numerical values used from the following publication:

> Menz, M. D.; Ye, P.; Firouzi, K.; *et al.* Radiation force as a physical mechanism for ultrasonic neurostimulation of the ex vivo retina. *The Journal of Neuroscience* **2019**, *39*, 6251--6264. https://doi.org/10.1523/JNEUROSCI.2394-18.2019.

The Figure 5c and Figure 7c numerical values used in the present study were supplied by the original study authors. The present repository does not include source images, correspondence, participant-level information, or any personally identifiable information. All files under `results/` are processed data or simulation outputs generated for the accompanying study.

Users who reuse the Menz-derived inputs should cite the original publication in addition to the accompanying study and this repository.

## Software requirements

The deposited verification script requires Python 3.10 or later and uses only the Python standard library. The optional full model recomputation additionally requires the packages listed in `requirements.txt`.

To create an optional isolated Python environment and install the model package:

~~~bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
~~~

## Quick verification of the reported results

From the repository root, run:

~~~bash
python scripts/verify_results.py
~~~

The script recalculates and checks the fold-specific and pooled LOFO statistics, Monte Carlo summaries, K-like branch ablation scores, mechanism-comparison scores, and the Figure 2 association statistic. A successful execution ends with:

~~~text
ALL CHECKS PASSED
~~~

The verification script writes no files and does not require installation of third-party packages.

## Optional regeneration of the nested search

After installing the optional model dependencies, the full nested search can be regenerated with:

~~~bash
python -m menz_core.studies.nested_predictive_validation --mode full --workers 1 --outdir results/recomputed_nested
~~~

This stochastic calculation is substantially more computationally intensive than the quick-verification workflow. Candidate-level prediction caches are not included because they can be regenerated from the deposited code. The complete search trace and all point-level outputs required to verify the reported summary metrics are provided.

## Interpretation of key variables

- `menz_response` denotes the response on the published experimental scale.
- `model_spike_count_mean` denotes the simulated active-window spike count per neuron per trial before observation mapping.
- `predicted_response` denotes the model prediction after application of the shared non-negative affine observation mapping.
- LOFO \(Q^2\) and RMSE assess held-out mean-response prediction, whereas negative log predictive density and interval coverage additionally assess probabilistic calibration.
- Random seeds quantify Monte Carlo stability. They are not biological replicates.
- Exposure-screening outputs are contextual estimates and are not regulatory or ocular-safety determinations.

Detailed file-level definitions, units, and variable descriptions are provided in [DATA_DICTIONARY.md](DATA_DICTIONARY.md).

## File integrity

`SHA256SUMS.txt` records SHA-256 hashes for each deposited file. The manifest can be checked with a standard SHA-256 utility before analysis. The integrity manifest applies to the deposited release; generated outputs in a user-created directory are not expected to match it.

## Citation and use

When using this repository, please cite the accompanying manuscript, the original Menz *et al.* study for the experimental inputs, and the repository URL:

> ARF--RGC Predictive Benchmark. GitHub repository: https://github.com/BingaoZhang927/arf-rgc-predictive-benchmark

Please report the repository version or commit identifier used for any downstream analysis.

## Reproducibility boundary

This archive is designed to support transparent verification of the study's central quantitative claims. It does not constitute raw electrophysiological recording data, a molecular identification of a mechanosensitive potassium channel, or a regulatory safety dataset.
