import os
import pickle
import re

import numpy as np


INDEX_PATH = 'index/INDEX_general_PL.2020R1.lst'
PKL_DIR = 'output_all'


def parse_affinity_value(raw_value):
    units = {
        'mM': 1e-3,
        'uM': 1e-6,
        'nM': 1e-9,
        'pM': 1e-12,
    }

    for unit, factor in units.items():
        if unit in raw_value:
            num = float(raw_value.replace(unit, ''))
            return float(-np.log10(num * factor))

    return None


def load_affinity_dict(index_path):
    affinity_dict = {}

    with open(index_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('#'):
                continue

            parts = line.strip().split()
            if len(parts) < 4:
                continue

            complex_id = parts[0]
            affinity_str = parts[3]
            match = re.search(r'=(.*)', affinity_str)
            if not match:
                continue

            try:
                affinity = parse_affinity_value(match.group(1))
                if affinity is not None:
                    affinity_dict[complex_id] = affinity
            except Exception:
                # Invalid values are skipped to keep batch update robust.
                continue

    return affinity_dict


def main():
    affinity_dict = load_affinity_dict(INDEX_PATH)

    updated = 0
    missing = 0

    for file_name in os.listdir(PKL_DIR):
        if not file_name.endswith('.pkl'):
            continue

        file_path = os.path.join(PKL_DIR, file_name)
        complex_id = file_name.replace('.pkl', '')

        with open(file_path, 'rb') as f:
            sample = pickle.load(f)

        if complex_id in affinity_dict:
            sample['affinity'] = affinity_dict[complex_id]
            with open(file_path, 'wb') as f:
                pickle.dump(sample, f)
            updated += 1
        else:
            missing += 1

    print('Label eklenen:', updated)
    print('Label bulunamayan:', missing)


if __name__ == '__main__':
    main()
