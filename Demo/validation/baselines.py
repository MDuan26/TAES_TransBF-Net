"""Compute classical beamformers from each simulated input batch."""
import math
import torch
from settings import DIAGONAL_LOADING, GSC, METHODS
from .signal import mvdr_weight, mvdr_weight_from_steering
from .gsc import beamform, arcsine_beamform


@torch.no_grad()
def compute_weights(batch):
    if any(not math.isfinite(v) or v < 0 for v in DIAGONAL_LOADING.values()):
        raise ValueError('MVDR loading must be finite and nonnegative.')
    for key in ('hq_step_size', 'one_bit_step_size'):
        if not math.isfinite(GSC[key]) or not 0 <= GSC[key] < 2:
            raise ValueError(f'{key} must lie in [0, 2).')
    if type(GSC['passes']) is not int or GSC['passes'] < 1 or not math.isfinite(GSC['epsilon']) or GSC['epsilon'] <= 0:
        raise ValueError('GSC requires positive integer passes and finite positive epsilon.')
    a = batch['desired_steering']
    weights = {
        'Optimal': mvdr_weight_from_steering(batch['R_in_true'], a, DIAGONAL_LOADING['Optimal']),
        'CBF': a / a.abs().square().sum(-1).clamp_min(1e-8)[:, None],
    }
    for method, key in (('MVDR', 'R_x_full'), ('1-Bit MVDR', 'R_q'),
                        ('Arcsine Law + MVDR', 'R_x_arcsine')):
        weights[method] = mvdr_weight(batch[key], batch['desired_angle'], DIAGONAL_LOADING[method])
    for method, key, prefix in (('HQ-GSC-NLMS', 'GSC_X', 'hq'),
                                ('1BQ-GSC-NLMS', 'GSC_Q', 'one_bit')):
        weights[method] = beamform(batch[key], batch['desired_angle'],
            step_size=GSC[prefix+'_step_size'], diagonal_loading=GSC[prefix+'_diagonal_loading'],
            epsilon=GSC['epsilon'], passes=GSC['passes'])
    weights['Arc-GSC'] = arcsine_beamform(batch['R_x_arcsine'], batch['desired_angle'],
                                        diagonal_loading=GSC['arcsine_diagonal_loading'])
    if any(not torch.isfinite(w).all() for w in weights.values()):
        raise FloatingPointError('Nonfinite baseline weights.')
    return {method: weights[method] for method in METHODS if method != 'Ours'}
