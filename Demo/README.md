Validation scripts for two beampattern scenarios and output SINR versus input SNR. Classical baselines are recomputed; `Ours` uses the supplied output beam weights for fixed scenarios. Network code and model parameters are not included.

## Installation and Usage

Use Python 3.10 or later with the dependencies in `requirements.txt`. Computation runs on the CPU; a GPU and MATLAB are not required. Keep `reference_data/` alongside the scripts.

Run from the `Demo` directory:

```sh
python -m pip install -r requirements.txt
python run_validation.py
```

To run experiments separately:

```sh
# Both beampattern scenarios
python validate_beampattern.py

# SINR versus SNR
python validate_sinr_snr.py
```

Use `python run_validation.py --help` for available options.

## Experiments

Shared settings: 16 sensors, 20 snapshots, desired angle 0°, total input SIR −10 dB, and 500 Monte Carlo trials.

| Experiment | Interference angles | Input SNR | Interference power ratio |
|---|---|---|---|
| Single-interferer beampattern | −10° | 0 dB | One interferer |
| Two-interferer beampattern | −10°, 16° | 0 dB | Fixed 1:1 |
| SINR versus SNR | −10°, 16° | −20 to 10 dB, step 5 dB | Random Dirichlet(1,1) |

Beampatterns use sample 0 over −90° to 90°, without zoomed views. The SINR curve shows the mean of per-trial SINR values in dB.

## Results and Settings

Default results are saved under `results/with_ours/full/`, with one directory per experiment. Outputs include PNG/SVG figures, CSV/JSON results, and MAT data.

Experiment settings are in `settings.py`. The supplied `Ours` outputs require matching scenarios and inputs. Changed scenarios require new reference outputs; use `--baselines-only` to run classical methods without them.
