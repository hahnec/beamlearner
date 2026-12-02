"""
Validate utils/bmode_metrics.py against the official PICMUS evaluation: the reference reconstructions shipped with
PICMUS are scored in Python and compared with the scores written by the MATLAB evaluation code (evaluation/*.txt).
"""

import re
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.bmode_metrics import picmus_contrast_scores, picmus_resolution

root = Path(__file__).resolve().parents[1] / 'data' / 'picmus' / 'archive_to_download'

# order in which the MATLAB writers print per-target scores (1-based target indices)
print_order = {
    ('resolution_distorsion', 'simu'): list(range(1, 9)) + [9, 10, 11, 3, 12, 13, 14] + [15, 16, 17, 7, 18, 19, 20],
    ('resolution_distorsion', 'expe'): [1, 2, 3, 4, 5, 6, 4, 7],
    ('contrast_speckle', 'simu'): [4, 5, 6, 1, 2, 3, 7, 8, 9],
    ('contrast_speckle', 'expe'): [1, 2],
}


def read_group(path):
    with h5py.File(path, 'r') as f:
        group = f['US/US_DATASET0000']
        return {key: group[key][()] for key in group.keys() if isinstance(group[key], h5py.Dataset)}


def read_image(path):
    with h5py.File(path, 'r') as f:
        group = f['US/US_DATASET0000']
        env = np.abs(group['data/real'][()] + 1j*group['data/imag'][()]).swapaxes(-2, -1)
        return env, group['number_plane_waves'][()].astype(int)


def parse_reference(path):
    """ returns {section: (means, per-target values)} from an evaluation txt file """
    sections, name = {}, None
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith('#') and line != '#END':
            name, means, values = line[1:].strip(), [], []
            sections[name] = (means, values)
        elif name and line.startswith('Mean'):
            means.extend(float(v) for v in re.findall(r'-?\d+\.?\d*', line.split(':')[1]))
        elif name and re.fullmatch(r'[-\d.\s]+', line):
            values.extend(float(v) for v in line.split())
    return sections


def section_name(n_pw):
    return 'C%d' % n_pw if n_pw in (1, 11, 75) else 'BONUS-C%d' % n_pw


def validate(phantom, acq, data):

    acquisition = {'simu': 'simulation', 'expe': 'experiments'}[acq]
    ref_path = root / 'evaluation' / phantom / f'{phantom}_{acq}_evaluation_from_{data}.txt'
    img_path = root / 'reconstructed_image' / acquisition / phantom / f'{phantom}_{acq}_img_from_{data}.hdf5'
    if not ref_path.exists() or not img_path.exists():
        return None

    scan = read_group(root / 'database' / acquisition / phantom / f'{phantom}_{acq}_scan.hdf5')
    pht = read_group(root / 'database' / acquisition / phantom / f'{phantom}_{acq}_phantom.hdf5')
    envs, n_pws = read_image(img_path)
    reference = parse_reference(ref_path)
    order = np.array(print_order[(phantom, acq)]) - 1

    max_diff = {'means': 0., 'targets': 0.}
    for env, n_pw in zip(envs, n_pws):
        if section_name(n_pw) not in reference:
            continue
        ref_means, ref_values = (np.array(v) for v in reference[section_name(n_pw)])
        if phantom == 'contrast_speckle':
            scores = picmus_contrast_scores(env, scan['x_axis'], scan['z_axis'], pht['phantom_occlusionCenterX'],
                                            pht['phantom_occlusionCenterZ'], pht['phantom_occlusionDiameter'],
                                            pht['phantom_lateralResolution'][0])
            means, values = np.array([scores.mean()]), scores[order]
        else:
            sca = pht['scatterers_positions']
            scores = picmus_resolution(env, scan['x_axis'], scan['z_axis'], sca[0], sca[2])
            means, values = scores.mean(0), scores[order].ravel()
        diff_means = np.abs(np.round(means, 2) - ref_means).max()
        diff_targets = np.abs(np.round(values, 2) - ref_values).max()
        print(f'{phantom:22s} {acq} {data} {section_name(n_pw):9s} means {np.round(means, 2)} vs {ref_means}  '
              f'max diff: means {diff_means:.3f}, targets {diff_targets:.3f}')
        max_diff['means'] = max(max_diff['means'], diff_means)
        max_diff['targets'] = max(max_diff['targets'], diff_targets)

    return max_diff


if __name__ == '__main__':

    results = {}
    for phantom in ('contrast_speckle', 'resolution_distorsion'):
        for acq in ('simu', 'expe'):
            for data in ('iq', 'rf'):
                result = validate(phantom, acq, data)
                if result is not None:
                    results[(phantom, acq, data)] = result

    worst = max(max(r.values()) for r in results.values())
    print(f'\n{len(results)} reference files checked, largest deviation from MATLAB scores: {worst:.3f}')
    sys.exit(0 if worst <= .011 else 1)
