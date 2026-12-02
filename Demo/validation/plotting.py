"""One full beampattern per scene and one SINR versus SNR chart."""
import csv
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from settings import ROOT, PATTERN_Y_LIMITS, SNR_PLOT_METHODS

STYLES = {
    'Optimal': ('#f03370', 'o', '-'), 'CBF': ('#7d2e8e', None, '-'),
    'HQ-GSC-NLMS': ('#1aa6a6', 'v', '--'), '1BQ-GSC-NLMS': ('#a6591a', 'p', '-.'),
    'Arc-GSC': ('#33a14d', 's', '-'), 'MVDR': ('#4dbdee', '*', '-'),
    '1-Bit MVDR': ('#0072bd', 'x', '-'), 'Arcsine Law + MVDR': ('#edae20', '^', '-'),
    'Ours': ('#0073bd', 'D', '-'),
}


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot export an empty table.')
    with Path(path).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _finish(fig, ax, folder, name):
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.24))
    fig.tight_layout()
    for extension in ('png', 'svg'):
        fig.savefig(folder / f'{name}.{extension}', dpi=220, bbox_inches='tight')
    plt.close(fig)


def save_pattern(folder, data, metadata):
    angles = data['angle_deg']
    fig, ax = plt.subplots(figsize=(10, 6))
    for index, method in enumerate(data['methods']):
        color, marker, style = STYLES[str(method)]
        ax.plot(angles, data['response_db'][index], label=str(method), color=color,
                marker=marker, markevery=10, markersize=4, linewidth=1.5, linestyle=style)
    ax.axvline(float(data['desired_angle_deg']), color='black', linestyle='-.', alpha=0.5)
    for angle in data['interference_angles_deg']:
        ax.axvline(angle, color='gray', linestyle=':', alpha=0.6)
    ax.set(xlabel='Angle (deg)', ylabel='Normalized response (dB)',
           xlim=(float(angles[0]), float(angles[-1])), ylim=PATTERN_Y_LIMITS)
    ax.set_xticks(np.arange(-90, 91, 30))
    _finish(fig, ax, folder, 'beampattern')
    rows = [dict(angle_deg=float(angle), **{str(m): float(data['response_db'][j, i])
            for j, m in enumerate(data['methods'])}) for i, angle in enumerate(angles)]
    write_csv(folder / 'beampattern.csv', rows)
    savemat(folder / 'beampattern.mat', {**data, 'metadata_json': json.dumps(metadata)}, do_compression=True)


def save_snr(folder, summary, metadata):
    points = sorted({r['input_snr_db'] for r in summary})
    methods = [m for m in SNR_PLOT_METHODS if any(r['method'] == m for r in summary)]
    lookup = {(r['input_snr_db'], r['method']): r for r in summary}
    means = np.asarray([[lookup[x, m]['mean_sinr_db'] for x in points] for m in methods])
    deviations = np.asarray([[lookup[x, m]['std_sinr_db'] for x in points] for m in methods])
    fig, ax = plt.subplots(figsize=(9, 6))
    for i, method in enumerate(methods):
        color, marker, style = STYLES[method]
        ax.plot(points, means[i], label=method, color=color, marker=marker,
                linestyle=style, linewidth=1.7, markersize=5)
    ax.set(xlabel='Input SNR (dB)', ylabel='Output SINR (dB)')
    ax.set_xticks(points)
    _finish(fig, ax, folder, 'sinr_vs_snr')
    savemat(folder / 'sinr_vs_snr.mat', dict(input_snr_db=np.asarray(points),
        mean_sinr_db=means, std_sinr_db=deviations, methods=np.asarray(methods, dtype=object),
        metadata_json=json.dumps(metadata)), do_compression=True)


def render_outputs(folder, kind, pattern=None):
    """Keep plotting/scipy and torch in separate processes on mixed Conda setups."""
    if pattern is not None:
        np.savez_compressed(folder / 'beampattern_data.npz', **pattern)
    subprocess.run([sys.executable, '-B', '-m', 'validation.plotting',
                    '--folder', str(folder), '--kind', kind],
                   cwd=ROOT, check=True,
                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def main():
    import argparse
    import matplotlib
    matplotlib.use('Agg')
    global plt, savemat
    import matplotlib.pyplot as plt
    from scipy.io import savemat
    parser = argparse.ArgumentParser(description='Render saved public validation data.')
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--kind', choices=['beampattern', 'snr'], required=True)
    args = parser.parse_args()
    result = json.loads((args.folder / 'results.json').read_text(encoding='utf-8'))
    if args.kind == 'beampattern':
        with np.load(args.folder / 'beampattern_data.npz', allow_pickle=False) as stored:
            data = {key: stored[key].copy() for key in stored.files}
        save_pattern(args.folder, data, result['metadata'])
    else:
        save_snr(args.folder, result['summary'], result['metadata'])


if __name__ == '__main__':
    main()
