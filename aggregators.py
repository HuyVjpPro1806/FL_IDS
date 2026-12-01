"""Server aggregation of client model deltas, independent of TensorFlow."""
import numpy as np

BASELINE = 'fedavg_weighted'
DEFENSES = ('median', 'trimmed_mean', 'clipped_fedavg', 'krum', 'bulyan')
METHODS = (BASELINE, *DEFENSES)
DISPLAY = {'fedavg_weighted': 'FedAvg', 'median': 'Median', 'trimmed_mean': 'Trimmed Mean',
           'clipped_fedavg': 'FedAvg + L2 Clipping', 'krum': 'Krum', 'bulyan': 'Bulyan'}


def krum_scores(updates, bound):
    """Exclude the candidate itself, including when multiple updates are identical."""
    squared = np.sum(updates * updates, axis=1)
    distances = np.maximum(squared[:, None] + squared[None, :] - 2 * updates @ updates.T, 0)
    np.fill_diagonal(distances, np.inf)
    neighbors = len(updates) - bound - 2
    return np.sort(distances, axis=1)[:, :neighbors].sum(axis=1)


def aggregate(updates, sizes, method, bound=3, clip_norm=None):
    """Return a flat delta and an audit of the server's decision.

    Bulyan uses Flower's one-pass Multi-Krum candidate selection, followed by
    coordinate-wise averaging of the values closest to the candidate median.
    """
    updates = np.asarray(updates, dtype=np.float64)
    sizes = np.asarray(sizes, dtype=np.float64)
    if method not in METHODS:
        raise ValueError(f'Unknown aggregation method: {method}')
    if updates.ndim != 2 or not updates.shape[0] or not updates.shape[1] or not np.isfinite(updates).all():
        raise ValueError('Expected a finite, nonempty matrix of client deltas.')
    count = len(updates)
    if sizes.shape != (count,) or not np.isfinite(sizes).all() or (sizes <= 0).any():
        raise ValueError('Each client must have a positive, verified fit sample count.')
    if not isinstance(bound, int) or bound < 0:
        raise ValueError('The Byzantine bound must be a nonnegative integer.')
    info = {'received_updates': count, 'byzantine_bound': bound,
            'update_norms': np.linalg.norm(updates, axis=1).tolist(),
            'selected_indices': list(range(count))}
    if method == BASELINE:
        value = np.average(updates, axis=0, weights=sizes)
    elif method == 'median':
        value = np.median(updates, axis=0)
    elif method == 'trimmed_mean':
        if count <= 2 * bound:
            raise ValueError('Trimmed Mean requires n > 2 * bound.')
        value = np.sort(updates, axis=0)[bound:count-bound].mean(axis=0)
        info['trim_each_tail'] = bound
    elif method == 'clipped_fedavg':
        if clip_norm is None or not np.isfinite(clip_norm) or clip_norm <= 0:
            raise ValueError('Clipping needs a positive norm calibrated on clean training updates.')
        norms = np.asarray(info['update_norms'])
        factors = clip_norm / np.maximum(norms, clip_norm)
        value = np.average(updates * factors[:, None], axis=0, weights=sizes)
        info.update(clip_norm=float(clip_norm), clipped_updates=int(np.count_nonzero(norms > clip_norm)))
    else:
        minimum = 4 * bound + 3 if method == 'bulyan' else 2 * bound + 3
        if count < minimum:
            raise ValueError(f'{DISPLAY[method]} requires at least {minimum} updates in this round.')
        scores = krum_scores(updates, bound)
        order = np.argsort(scores, kind='stable')
        info['krum_scores'] = scores.tolist()
        if method == 'krum':
            selected = order[:1]
            value = updates[selected[0]].copy()
        else:
            selected = order[:count-2*bound]
            candidates = updates[selected]
            median = np.median(candidates, axis=0)
            retained = count - 4 * bound
            closest = np.argsort(np.abs(candidates - median), axis=0, kind='stable')[:retained]
            value = np.take_along_axis(candidates, closest, axis=0).mean(axis=0)
            info.update(selection_rule='one_pass_multi_krum', retained_per_coordinate=retained)
        info['selected_indices'] = selected.tolist()
    if not np.isfinite(value).all():
        raise FloatingPointError('Server aggregation produced a nonfinite delta.')
    return value, info


def malicious_clients(names, seed, count):
    """One fixed adversarial cohort per seed, shared by all methods."""
    if not 0 <= count < len(names):
        raise ValueError('Invalid malicious-client count.')
    order = np.random.default_rng(np.random.SeedSequence([int(seed), 7829])).permutation(len(names))
    selected = set(order[:count])
    return [name for index, name in enumerate(names) if index in selected]
