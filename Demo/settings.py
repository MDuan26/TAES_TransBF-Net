"""Public validation scenes and classical baseline parameters only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCE_DIRECTORY = ROOT / 'reference_data'
RESULTS_DIRECTORY = ROOT / 'results'

COMMON = dict(M=16, snapshots=20, desired_angle_deg=0.0, signal_power=1.0,
              total_sir_db=-10.0, num_mc=500, test_seed=2020)
SCENES = {
    'beampattern_single': dict(COMMON, kind='beampattern', snr_db=0.0,
        interferer_angles_deg=[-10.0], interference_ratio_mode='fixed',
        interference_ratios=[1.0]),
    'beampattern_double': dict(COMMON, kind='beampattern', snr_db=0.0,
        interferer_angles_deg=[-10.0, 16.0], interference_ratio_mode='fixed',
        interference_ratios=[1.0, 1.0]),
    'sinr_snr': dict(COMMON, kind='snr', interferer_angles_deg=[-10.0, 16.0],
        interference_ratio_mode='random', random_ratio_alpha=1.0,
        rng_offset=1100000,  # Preserve the original unified runner's experiment='all' seed offset.
        snr_values=[-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0]),
}

# Relative loading coefficients, scaled by mean covariance diagonal.
DIAGONAL_LOADING = {'Optimal': 0.0, 'MVDR': 1.8,
                    '1-Bit MVDR': 1.5, 'Arcsine Law + MVDR': 2.0}
GSC = dict(hq_step_size=0.1, one_bit_step_size=0.1,
           hq_diagonal_loading=1.0, one_bit_diagonal_loading=0.01,
           arcsine_diagonal_loading=2.15, epsilon=1e-8, passes=1)
METHODS = ['Optimal', 'CBF', 'HQ-GSC-NLMS', '1BQ-GSC-NLMS', 'Arc-GSC',
           'MVDR', '1-Bit MVDR', 'Arcsine Law + MVDR', 'Ours']
SNR_PLOT_METHODS = [m for m in METHODS if m != 'CBF']
ANGLE_GRID = (-90.0, 90.0, 361)
PATTERN_Y_LIMITS = (-70.0, 0.0)
BATCH_SIZE = 128
