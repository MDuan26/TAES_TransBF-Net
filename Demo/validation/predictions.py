"""Read sample-matched output beam weights, never network parameters."""
import hashlib
import json
import numpy as np
import torch

SCHEMA = 'beam-output-reference-v1'


def scene_signature(scene):
    return hashlib.sha256(json.dumps(scene, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


def input_hashes(batch):
    result = []
    for index in range(len(batch['R_q'])):
        digest = hashlib.sha256()
        for key in ('R_q', 'desired_angle'):
            array = batch[key][index].detach().cpu().contiguous().numpy()
            digest.update(key.encode())
            digest.update(str(array.dtype).encode())
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
        result.append(digest.hexdigest())
    return np.asarray(result, dtype='<U64')


class ReferencePredictions:
    def __init__(self, folder, experiment, scene):
        manifest_path = folder / 'manifest.json'
        if not manifest_path.is_file():
            raise FileNotFoundError(f'Missing reference manifest: {manifest_path}. Use --baselines-only to omit Ours.')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('schema') != SCHEMA:
            raise ValueError('Unsupported reference manifest schema.')
        entry = manifest['experiments'][experiment]
        if entry['scene_signature'] != scene_signature(scene):
            raise ValueError(f'{experiment}: scene changed. New Ours predictions are required; use --baselines-only for new baseline scenes.')
        path = folder / f'{experiment}.npz'
        if not path.is_file():
            raise FileNotFoundError(f'Missing Ours reference: {path}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'{experiment}: reference file checksum mismatch.')
        with np.load(path, allow_pickle=False) as data:
            self.weights = data['beam_weights'].copy()
            self.hashes = data['input_sha256'].copy()
            self.ids = data['sample_ids'].copy()
            self.snrs = data['snr_db'].copy()
            metadata = json.loads(str(data['metadata_json'].item()))
        snrs = scene['snr_values'] if scene['kind'] == 'snr' else [scene['snr_db']]
        expected = (len(snrs), scene['num_mc'], scene['M'])
        if metadata.get('schema') != SCHEMA or metadata.get('scene_signature') != scene_signature(scene):
            raise ValueError('Reference metadata does not match the requested scene.')
        if self.weights.shape != expected or not np.iscomplexobj(self.weights) or not np.isfinite(self.weights).all():
            raise ValueError('Invalid reference beam-weight array.')
        if self.hashes.shape != expected[:2] or self.hashes.dtype.kind != 'U':
            raise ValueError('Invalid reference input hashes.')
        if not np.array_equal(self.ids, np.arange(scene['num_mc'])) or not np.array_equal(self.snrs, snrs):
            raise ValueError('Reference sample IDs or SNR points do not match.')

    def get(self, snr_db, batch):
        points = np.flatnonzero(self.snrs == snr_db)
        if len(points) != 1:
            raise ValueError(f'No unique Ours reference for SNR={snr_db}.')
        index = int(points[0])
        ids = batch['sample_id'].cpu().numpy()
        if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= len(self.ids)):
            raise ValueError('Reference sample ID out of range.')
        if not np.array_equal(self.hashes[index, ids], input_hashes(batch)):
            raise ValueError('Input mismatch: cannot reuse Ours outputs for different samples. '
                             'Use the documented PyTorch version or regenerate matching references privately.')
        return torch.from_numpy(self.weights[index, ids].copy())
