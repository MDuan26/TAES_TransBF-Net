# VF7-demo: Public Validation Scripts

This directory validates three fixed beamforming experiments. The scripts recompute the classical baselines. For `Ours`, they load the supplied output beam weights for each sample and recompute the beampatterns and output SINR. No network definitions, neural network parameters, training code, or model checkpoints are included.

This is **output verification for fixed scenarios**, not independent execution of neural network inference. It does not validate the training process or model performance on arbitrary new scenarios. The supplied vectors `w` are array beamforming weights, not trainable neural network parameters.

## Running the Scripts

Use Python 3.10 or later and run the following commands from this directory:

```powershell
python -m pip install -r requirements.txt
python run_validation.py
```

On the development machine, the existing `MinGPU` environment can be activated with `conda activate MinGPU`. The default Anaconda environment on that machine does not have PyTorch installed. Validation runs on the CPU and does not require CUDA or a GPU.

All default input and output paths are resolved relative to this directory, regardless of the working directory used to launch the scripts. Reference outputs were generated with PyTorch 2.11.0, so this version is pinned in the requirements. Strict input hash checks may reject differing inputs generated on other platforms or with different numerical libraries. If a mismatch occurs, use a compatible environment or regenerate matching reference data rather than bypassing the checks.

```powershell
# Generate both full beampatterns, without zoomed views
python validate_beampattern.py

# Run only the two-interferer beampattern experiment
python validate_beampattern.py --experiments beampattern_double

# Run only SINR versus SNR
python validate_sinr_snr.py

# Quick check: use the first 4 samples for each scenario and SNR point
python run_validation.py --num-mc 4

# Compute classical baselines only, without reference outputs
python run_validation.py --baselines-only
```

Common options: `--num-mc` (1–500), `--batch-size`, `--reference-dir`, `--out-dir`, and `--baselines-only`. Runs with fewer samples are intended for quick checks, not formal performance evaluation.

## Experiments

Shared settings: an ideal uniform linear array (ULA) with half-wavelength spacing, 16 sensors, 20 snapshots, a desired angle of 0°, desired signal power of 1, total input SIR of −10 dB, test seed 2020, and 500 Monte Carlo (MC) trials by default.

| Experiment | Interference angles | Input SNR | Interference power allocation |
|---|---|---|---|
| `beampattern_single` | −10° | 0 dB | One interferer with power 10 |
| `beampattern_double` | −10°, 16° | 0 dB | Fixed 1:1 ratio, with power 5 per interferer |
| `sinr_snr` | −10°, 16° | −20 to 10 dB in 5 dB steps | Random Dirichlet(1,1) ratios per sample, with total interference power 10 |

Both beampattern experiments use the predetermined **sample_id=0** for their respective scenarios; samples are not selected based on performance. Each beampattern covers −90° to 90° with 361 points. Each curve is normalized by its maximum response over this full angular grid and displayed from −70 to 0 dB. No zoomed views are generated.

For a given MC sample, the SNR sweep shares the underlying signal, interference, and noise waveforms, as well as the interference power ratios, across all SNR points. Only the noise amplitude changes. At each point, output SINR is computed in dB for each sample and then averaged arithmetically. `std_sinr_db` is the sample standard deviation with an N−1 denominator. The chart displays means only; standard deviations are retained in the data tables.

To reproduce the experiments saved by the original unified runner, the SNR waveform seed is `2020 + 1100000 + sample_id`, and the power-ratio seed adds another `2000000`. This offset is explicit in `settings.py`, so separating the experiment into a standalone script preserves the original random samples.

The metric is `SINR = P_s * |w^H a_s|^2 / (w^H R_in_true w)`, followed by conversion to dB. The Optimal baseline uses the true interference-plus-noise covariance as an ideal reference.

The comparison methods are Optimal, CBF, MVDR, 1-Bit MVDR, Arcsine Law + MVDR, HQ-GSC-NLMS, 1BQ-GSC-NLMS, Arc-GSC, and Ours. Following the original plotting selection, the SNR chart omits CBF, but its results remain in the CSV summaries. All diagonal loading coefficients, GSC step sizes, and pass counts are explicit in `settings.py`.

## Outputs

Full evaluation results are saved under `results/with_ours/full/`, with a separate directory for each of the three experiments.

- Every experiment: `cases.csv`, `summary.csv`, and `results.json`.
- Each beampattern experiment: one `beampattern.png` / `.svg` figure, plus `.csv` / `.mat` numerical data.
- The SNR experiment: one `sinr_vs_snr.png` / `.svg` figure, plus `.mat` numerical data.

MAT files can be read directly in MATLAB, but running MATLAB is not required for validation. Results with fewer samples are placed under `mc_N`; baseline-only results are placed under `baselines_only`, keeping them separate from full Ours evaluations. Repeating the same mode, sample budget, and experiment updates that experiment's directory.

`beampattern_data.npz` stores the corresponding public plotting arrays. Plotting runs in an automatically launched, separate Python subprocess to avoid OpenMP runtime conflicts between PyTorch and plotting libraries in mixed Conda environments.

## Reference Outputs and Sample Matching

The three NPZ files under `reference_data/` contain only the following fields:

| Field | Description |
|---|---|
| `beam_weights` | Complex beamforming vectors with shape `[number_of_SNR_points, 500, 16]` |
| `sample_ids` | Zero-based sample indices |
| `snr_db` | Input SNR at each point |
| `input_sha256` | Input hash of each sample's `R_q` and desired angle |
| `metadata_json` | Public experiment identifier, format version, and scene hash |

`manifest.json` records the physical scenarios, file SHA-256 hashes, and scene hashes. It contains no model architecture, slot counts, hidden layers, training configuration, or local checkpoint paths. SHA-256 detects data mismatches and accidental changes; it is not third-party certification of the outputs' origin.

At runtime, the scripts first check the file and scene hashes, then verify each sample's input. Missing data, changed scenarios, mismatched samples, and nonfinite outputs raise errors. Random weights or other methods are never substituted for Ours.

You can edit `settings.py` and use `--baselines-only` to evaluate new scenarios. To obtain Ours curves for a new scenario, matching outputs must be regenerated in an environment that has access to the private model. Changing scenarios, filenames, or hashes alone cannot produce valid model predictions.

## Publication Scope

Publish the scripts in this `Demo` directory, `requirements.txt`, this README, and `reference_data/`. The `results/` directory can be included as supplementary results; `.gitignore` excludes it by default.

Do not include private code, model checkpoints, or local export tools from the parent directories. This directory runs without those files. The original source code remains unchanged.

See `VERIFICATION.json` for numerical comparisons against the original implementation, reference file checks, and standalone execution checks. It contains no network architecture information.
