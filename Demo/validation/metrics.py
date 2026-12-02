"""Metrics derived from final beam weights and physical ground truth."""
import numpy as np
import torch
from .signal import power_to_db, sinr_from_weight, beam_response_db


def sample_rows(weights, batch, scene, snr_db):
    rows = []
    ids = batch['sample_id'].tolist()
    for method, w in weights.items():
        sinrs = power_to_db(sinr_from_weight(w, batch['desired_angle'],
            batch['desired_power'], batch['R_in_true'],
            desired_steering=batch['desired_steering'])).cpu().tolist()
        for i, sample_id in enumerate(ids):
            powers = batch['interference_powers'][i].tolist()
            rows.append(dict(sample_id=sample_id, method=method, input_snr_db=snr_db,
                output_sinr_db=sinrs[i], total_sir_db=scene['total_sir_db'],
                interference_powers=' '.join(f'{p:.12g}' for p in powers)))
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['input_snr_db'], row['method']), []).append(row['output_sinr_db'])
    return [dict(input_snr_db=snr, method=method, num_mc=len(values),
                 mean_sinr_db=float(np.mean(values)),
                 std_sinr_db=float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)
            for (snr, method), values in groups.items()]


def pattern_data(weights, scene, grid):
    methods = list(weights)
    response = torch.cat([beam_response_db(weights[m][:1], grid) for m in methods]).cpu().numpy()
    return dict(angle_deg=grid.cpu().numpy(), response_db=response,
                methods=np.asarray(methods, dtype=str),
                beam_weights=np.stack([weights[m][0].cpu().numpy() for m in methods]),
                sample_id=np.asarray(0),
                desired_angle_deg=np.asarray(scene['desired_angle_deg']),
                interference_angles_deg=np.asarray(scene['interferer_angles_deg']))
