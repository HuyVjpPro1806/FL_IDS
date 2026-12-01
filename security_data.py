"""Reproduce the fixed fit subset shared by every poisoning-sweep method."""
import json
from pathlib import Path
import numpy as np
from common import dump, digest_file, protocol_digest


def view_identity(manifest, excluded_samples, exclusion_seed):
    return protocol_digest({'source_identity': manifest['identity'], 'excluded_samples': excluded_samples,
                            'exclusion_seed': exclusion_seed, 'policy': 'balanced_fit_exclusion_v1',
                            'code': digest_file(Path(__file__))})


def prepare_view(source, manifest, destination, excluded_samples, exclusion_seed):
    source, destination = Path(source), Path(destination)
    identity = view_identity(manifest, excluded_samples, exclusion_seed)
    marker = destination/'manifest.json'
    if marker.exists():
        saved = json.loads(marker.read_text(encoding='utf-8'))
        if saved['identity'] != identity:
            raise ValueError('Training subset changed; use a fresh experiment directory.')
        for relative, expected in saved['sha256'].items():
            if digest_file(destination/relative) != expected:
                raise ValueError(f'Changed training subset: {relative}')
        return saved
    if not isinstance(excluded_samples, int) or excluded_samples < 0 or excluded_samples % 2:
        raise ValueError('Use a nonnegative even number of excluded fit samples.')
    names = list(manifest['datasets'])
    labels = [np.memmap(source/name/'fit_y_binary.bin', dtype=np.int32, mode='r') for name in names]
    selected = [[] for _ in names]
    rng = np.random.default_rng(exclusion_seed)
    for target in (0, 1):
        positions = [np.flatnonzero(y == target) for y in labels]
        lengths = np.array([len(p) for p in positions])
        if lengths.sum() < excluded_samples//2:
            raise ValueError('Not enough fit examples for the balanced exclusion policy.')
        chosen = rng.choice(int(lengths.sum()), excluded_samples//2, replace=False)
        limits = np.r_[0, np.cumsum(lengths)]
        for i, possible in enumerate(positions):
            local = chosen[(chosen >= limits[i]) & (chosen < limits[i+1])] - limits[i]
            selected[i].extend(possible[local].tolist())
    destination.mkdir(parents=True, exist_ok=True)
    clients, checksums = {}, {}
    for index, name in enumerate(names):
        excluded = np.array(sorted(selected[index]), dtype=np.int64)
        y = labels[index]
        x = np.memmap(source/name/'fit_x.bin', dtype=np.float32, mode='r', shape=(len(y), 39))
        keep = np.ones(len(y), dtype=bool)
        keep[excluded] = False
        if not keep.any():
            raise ValueError(f'Fit exclusion emptied client {name}.')
        folder = destination/'clients'/name
        folder.mkdir(parents=True, exist_ok=True)
        np.asarray(x[keep], dtype=np.float32).tofile(folder/'fit_x.bin')
        np.asarray(y[keep], dtype=np.int32).tofile(folder/'fit_y_binary.bin')
        np.save(folder/'excluded_indices.npy', excluded, allow_pickle=False)
        clients[name] = {'source_fit_rows': len(y), 'fit_rows': int(keep.sum()),
                         'excluded_rows': len(excluded)}
        for file in folder.iterdir():
            checksums[file.relative_to(destination).as_posix()] = digest_file(file)
    saved = {'identity': identity, 'source_identity': manifest['identity'], 'excluded_samples': excluded_samples,
             'exclusion_seed': exclusion_seed, 'excluded_class_counts': {'Benign': excluded_samples//2, 'Attack': excluded_samples//2},
             'clients': clients, 'exclusion_source': 'prepared_fit_only',
             'same_training_subset_for_all_methods': True, 'validation_test_unchanged': True,
             'preprocessing': 'frozen baseline fit-only per-client scalers', 'sha256': checksums}
    dump(marker, saved)
    return saved
