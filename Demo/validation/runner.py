"""Command-line execution of the three public validation experiments."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from settings import (SCENES, REFERENCE_DIRECTORY, RESULTS_DIRECTORY, BATCH_SIZE,
                      ANGLE_GRID, METHODS, DIAGONAL_LOADING, GSC)
from .scenes import batches
from .baselines import compute_weights
from .predictions import ReferencePredictions, scene_signature
from .metrics import sample_rows, summarize, pattern_data
from .plotting import write_csv, render_outputs


@torch.no_grad()
def run_experiment(name, *, num_mc=None, batch_size=BATCH_SIZE,
                   reference_dir=REFERENCE_DIRECTORY, out_dir=RESULTS_DIRECTORY,
                   baselines_only=False):
    scene = copy.deepcopy(SCENES[name])
    count = scene['num_mc'] if num_mc is None else num_mc
    if not 1 <= count <= scene['num_mc']:
        raise ValueError(f'num_mc must be between 1 and {scene["num_mc"]}.')
    if batch_size < 1:
        raise ValueError('batch_size must be positive.')
    reference = None if baselines_only else ReferencePredictions(Path(reference_dir), name, scene)
    points = scene['snr_values'] if scene['kind'] == 'snr' else [scene['snr_db']]
    rows, pattern = [], None
    for snr in points:
        for batch in batches(scene, snr, count, batch_size):
            weights = compute_weights(batch)
            if reference is not None:
                weights['Ours'] = reference.get(snr, batch)
            weights = {method: weights[method] for method in METHODS if method in weights}
            rows.extend(sample_rows(weights, batch, scene, snr))
            if scene['kind'] == 'beampattern' and pattern is None:
                pattern = pattern_data(weights, scene, torch.linspace(*ANGLE_GRID))
        print(f'{name}: SNR={snr:g} dB, {count} samples completed', flush=True)
    summary = summarize(rows)
    expected_count = count * len(points) * (len(METHODS) - int(baselines_only))
    if len(rows) != expected_count or not all(np.isfinite(r['output_sinr_db']) for r in rows):
        raise ValueError('Incomplete or nonfinite validation results.')
    mode = 'baselines_only' if baselines_only else 'with_ours'
    budget = 'full' if count == scene['num_mc'] else f'mc_{count}'
    folder = Path(out_dir).resolve() / mode / budget / name
    folder.mkdir(parents=True, exist_ok=True)
    metadata = dict(schema='public-validation-v1', experiment=name,
        scene=scene, scene_signature=scene_signature(scene), evaluated_num_mc=count,
        ours_source='not_evaluated' if baselines_only else 'precomputed_output_beam_weights',
        batch_size=batch_size, computation_device='cpu', pytorch_version=str(torch.__version__),
        diagonal_loading=DIAGONAL_LOADING, gsc=GSC,
        pattern_sample_id=0 if pattern is not None else None,
        pattern_normalization='maximum over the full [-90,90] degree grid',
        statistics='mean of per-trial output SINR in dB; sample SD uses N-1',
        scope='Fixed-scene output verification, not independent neural-network inference.')
    write_csv(folder / 'cases.csv', rows)
    write_csv(folder / 'summary.csv', summary)
    (folder / 'results.json').write_text(json.dumps(dict(metadata=metadata, summary=summary),
        indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    render_outputs(folder, scene['kind'], pattern)
    print(f'Saved: {folder}', flush=True)
    return folder


def main(argv=None, allowed=None):
    choices = list(SCENES) if allowed is None else list(allowed)
    parser = argparse.ArgumentParser(description='Validate the published beamforming experiments; no network is loaded.')
    parser.add_argument('--experiments', nargs='+', choices=choices, default=choices)
    parser.add_argument('--num-mc', type=int, default=None, help='Use the first N reference samples; default 500.')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--reference-dir', type=Path, default=REFERENCE_DIRECTORY)
    parser.add_argument('--out-dir', type=Path, default=RESULTS_DIRECTORY)
    parser.add_argument('--baselines-only', action='store_true', help='Compute classical methods without Ours reference data.')
    args = parser.parse_args(argv)
    if len(set(args.experiments)) != len(args.experiments):
        parser.error('Duplicate experiments.')
    if args.batch_size < 1 or (args.num_mc is not None and args.num_mc < 1):
        parser.error('MC count and batch size must be positive.')
    torch.set_num_threads(1)
    for name in args.experiments:
        run_experiment(name, num_mc=args.num_mc, batch_size=args.batch_size,
            reference_dir=args.reference_dir, out_dir=args.out_dir, baselines_only=args.baselines_only)
