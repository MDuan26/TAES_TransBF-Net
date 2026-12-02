"""Deterministic test scenes. All generators run on CPU.

Beampattern uses the original test-set seed convention; the SNR experiment
shares source/noise realizations and interference ratios across all SNRs.
"""
import math
import random
import torch
from .signal import (complex_normal, steering_vector, hermitian,
                     sample_covariance, one_bit_covariance,
                     complex_one_bit_quantize)


def validate_scene(scene):
    if scene['kind'] not in ('beampattern', 'snr'):
        raise ValueError('Unknown experiment kind.')
    if scene['kind'] == 'snr' and (type(scene['rng_offset']) is not int or scene['rng_offset'] < 0):
        raise ValueError('rng_offset must be a nonnegative integer.')
    for key, minimum in (('M', 2), ('snapshots', 1), ('num_mc', 1), ('test_seed', 0)):
        if type(scene[key]) is not int or scene[key] < minimum:
            raise ValueError(f'{key} must be an integer >= {minimum}.')
    angles = [scene['desired_angle_deg'], *scene['interferer_angles_deg']]
    if len(angles) < 2 or not all(math.isfinite(a) and abs(a) <= 90 for a in angles):
        raise ValueError('Specify finite target/interference angles in [-90, 90].')
    snrs = scene['snr_values'] if scene['kind'] == 'snr' else [scene['snr_db']]
    if not snrs or not all(math.isfinite(x) for x in snrs) or len(set(snrs)) != len(snrs):
        raise ValueError('SNR values must be finite, nonempty and distinct.')
    if not math.isfinite(scene['signal_power']) or scene['signal_power'] <= 0:
        raise ValueError('Signal power must be positive and finite.')
    if not math.isfinite(scene['total_sir_db']):
        raise ValueError('Total SIR must be finite.')
    mode = scene['interference_ratio_mode']
    if mode == 'fixed':
        ratios = scene['interference_ratios']
        if len(ratios) != len(angles)-1 or not all(math.isfinite(v) and v > 0 for v in ratios):
            raise ValueError('Positive fixed ratios must match the interferer count.')
    elif mode == 'random':
        alpha = scene['random_ratio_alpha']
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('Dirichlet alpha must be positive and finite.')
    else:
        raise ValueError('Unknown interference power allocation mode.')


def _normalize(values):
    scale = max(values)
    scaled = [v / scale for v in values]
    return [v / math.fsum(scaled) for v in scaled]


def _source_powers(scene, rng):
    count = len(scene['interferer_angles_deg'])
    if scene['interference_ratio_mode'] == 'fixed':
        ratios = _normalize(scene['interference_ratios'])
    else:
        for _ in range(32):
            values = [rng.gammavariate(scene['random_ratio_alpha'], 1.0) for _ in range(count)]
            if all(math.isfinite(v) and v > 0 for v in values):
                ratios = _normalize(values)
                break
        else:
            raise ValueError('Dirichlet sampling underflow.')
    # The source sweep normalizes trial ratios again when applying the budget.
    scale = max(ratios)
    ratios = [v / scale for v in ratios]
    denominator = math.fsum(ratios)
    total = scene['signal_power'] * 10.0 ** (-scene['total_sir_db'] / 10.0)
    return [total * r / denominator for r in ratios]


def make_sample(scene, sample_id, snr_db):
    M, T = scene['M'], scene['snapshots']
    angles = scene['interferer_angles_deg']
    L = len(angles)
    ps = scene['signal_power']
    pn = ps / max(10.0 ** (snr_db / 10.0), 1e-12)
    pattern = scene['kind'] == 'beampattern'
    seed = scene['test_seed'] + (200000 if pattern else scene['rng_offset']) + sample_id
    generator = torch.Generator().manual_seed(seed * 13 + 17 if pattern else seed)
    power_rng = random.Random(seed if pattern else seed + 2000000)
    powers = _source_powers(scene, power_rng)
    a = steering_vector(torch.tensor(scene['desired_angle_deg']), M)
    ai = steering_vector(torch.tensor(angles), M)
    if pattern:
        si = complex_normal((L, T), generator=generator)
        s = complex_normal((T,), generator=generator) * math.sqrt(ps)
        noise = complex_normal((M, T), generator=generator) * math.sqrt(pn)
    else:
        s = complex_normal((T,), generator=generator) * math.sqrt(ps)
        si = complex_normal((L, T), generator=generator)
        noise = complex_normal((M, T), generator=generator) * math.sqrt(pn)
    si = si * torch.tensor(powers).sqrt()[:, None]
    interference = ai.T @ si
    desired = a[:, None] @ s[None, :]
    X = interference + noise + desired if pattern else desired + interference + noise
    arcsine, rq = one_bit_covariance(X)
    if pattern:
        source_cov = torch.diag(torch.tensor(powers)).to(torch.complex64)
        ri = hermitian(ai.T @ source_cov @ ai.T.conj().T)
    else:
        ri = torch.zeros(M, M, dtype=torch.complex64)
        for power, angle in zip(powers, angles):
            av = steering_vector(torch.tensor(angle), M)
            ri = ri + power * (av[:, None] @ av.conj()[None, :])
    rin = hermitian(ri + pn * torch.eye(M, dtype=torch.complex64))
    return dict(R_q=hermitian(rq), R_x_full=hermitian(sample_covariance(X)),
                R_x_arcsine=arcsine, R_in_true=rin, GSC_X=X,
                GSC_Q=complex_one_bit_quantize(X), desired_steering=a,
                desired_angle=torch.tensor(scene['desired_angle_deg'], dtype=torch.float32),
                desired_power=torch.tensor(ps, dtype=torch.float32),
                noise_power=torch.tensor(pn, dtype=torch.float32),
                interference_powers=torch.tensor(powers),
                sample_id=torch.tensor(sample_id, dtype=torch.int64))


def batches(scene, snr_db, num_mc, batch_size):
    validate_scene(scene)
    if not 1 <= num_mc <= scene['num_mc'] or batch_size < 1:
        raise ValueError('Invalid MC count or batch size.')
    for start in range(0, num_mc, batch_size):
        samples = [make_sample(scene, i, snr_db) for i in range(start, min(start+batch_size, num_mc))]
        yield {key: torch.stack([s[key] for s in samples]) for key in samples[0]}
