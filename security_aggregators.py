"""Experiment 2 aggregators. Keep the original baseline implementation frozen."""
from aggregators import aggregate as legacy_aggregate, malicious_clients, BASELINE

METHODS = (BASELINE, 'median', 'trimmed_mean', 'clipped_fedavg', 'krum')
DEFENSES = METHODS[1:]
DISPLAY = dict(zip(METHODS, ('FedAvg', 'Median', 'Trimmed Mean', 'FedAvg + L2 Clipping', 'Krum')))
BOUND_POLICY = 'match_malicious_count'
SERVER_KNOWLEDGE = 'exact_malicious_count_not_identities'


def bound_for_count(security, malicious_count, client_count):
    """Known-count benchmark: disclose the count, never client identities, to the server."""
    if security.get('bound_policy') != BOUND_POLICY or 'byzantine_bound' in security:
        raise ValueError('Use match_malicious_count without a fixed byzantine_bound.')
    if type(malicious_count) is not int or not 1 <= malicious_count < client_count:
        raise ValueError('The known malicious-client count must be an integer between 1 and n-1.')
    if client_count < 2*malicious_count+3:
        raise ValueError('Each known-count Krum case must satisfy n >= 2*m+3.')
    return malicious_count


def aggregate(updates, sizes, method, bound=None, clip_norm=None):
    if method not in METHODS:
        raise ValueError(f'Unsupported experiment 2 aggregator: {method}')
    if method in ('trimmed_mean', 'krum') and bound is None:
        raise ValueError('Trimmed Mean and Krum require an explicit known malicious-client count.')
    value, audit = legacy_aggregate(updates, sizes, method, bound if bound is not None else 0, clip_norm)
    if method == 'trimmed_mean':
        audit['retained_per_coordinate'] = len(updates)-2*bound
    elif method == 'krum':
        audit['krum_neighbors'] = len(updates)-bound-2
    return value, audit
