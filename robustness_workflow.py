"""Experiment 2: one-seed poisoning sweeps with a matched attacked FedAvg control.

This module deliberately leaves the original six baseline identity files untouched.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from common import ROOT, dump, digest_file, protocol_digest
import notebook_workflow as baseline
from security_aggregators import (METHODS, DEFENSES, BASELINE, malicious_clients,
                                 bound_for_count, BOUND_POLICY, SERVER_KNOWLEDGE)

DEFAULT_CONFIG = ROOT/'configs/robustness.json'
ATTACKS = ('label_flip_attack_to_benign', 'scaled_sign_flip', 'model_replacement')
METRICS = ('accuracy', 'macro_f1', 'f1', 'recall', 'far', 'fnr', 'mcc', 'balanced_accuracy', 'auc', 'pr_auc')


def settings(path=None):
    path = Path(path or DEFAULT_CONFIG).resolve()
    raw = json.loads(path.read_text(encoding='utf-8-sig'))
    allowed = {'extends', 'profile', 'workflow', 'models', 'security_run_directory', 'result_directory',
               'experiment_seeds', 'final_scenarios', 'security', 'training_subset'}
    if set(raw)-allowed:
        raise ValueError('Experiment 2 may not silently override baseline training/data settings.')
    base_path = ROOT/raw['extends']
    c = baseline.settings(base_path)
    baseline_models = set(c['models'])
    c.update({key: value for key, value in raw.items() if key != 'extends'})
    if (not c['models'] or len(set(c['models'])) != len(c['models'])
            or set(c['models'])-baseline_models):
        raise ValueError('Select distinct models supported by the frozen baseline.')
    if c.get('workflow') != 'security_sweep_v2':
        raise ValueError('Expected the experiment 2 security_sweep_v2 configuration.')
    if len(baseline.data_manifest(baseline.settings(base_path))['datasets']) != 15:
        raise ValueError('This study uses the unchanged 15-client partition.')
    if len(set(c['experiment_seeds'])) != len(c['experiment_seeds']) or not c['experiment_seeds']:
        raise ValueError('Configure distinct training seeds.')
    if not c['final_scenarios'] or set(c['final_scenarios'])-set(METHODS):
        raise ValueError('Unknown aggregator; Bulyan is not part of experiment 2.')
    security = c['security']
    if not security['attacks'] or set(security['attacks'])-set(ATTACKS):
        raise ValueError('Use the three poisoning conditions; FedAvg is the matched control.')
    counts = security['malicious_client_counts']
    if (not counts or len(set(counts)) != len(counts)
            or any(type(n) is not int or not 1 <= n < 15 for n in counts)):
        raise ValueError('Use distinct integer malicious-client counts between 1 and 14.')
    for count in counts:
        bound_for_count(security, count, 15)
    if security['model_replacement'] != {'target': 'attack_to_benign', 'scale_policy': 'inverse_malicious_fit_mass'}:
        raise ValueError('Unsupported model replacement recipe.')
    from federated_training import scaled_sign_flip_scale
    scaled_sign_flip_scale(c)
    subset = c['training_subset']
    if type(subset['excluded_samples']) is not int or subset['excluded_samples'] < 0 or subset['excluded_samples'] % 2:
        raise ValueError('Excluded fit count must be a nonnegative even integer.')
    c['_config_path'], c['_baseline_config'] = str(path), str(base_path.resolve())
    return c


def baseline_settings(c):
    return baseline.settings(c['_baseline_config'])


def run_root(c):
    return ROOT/c['security_run_directory']


def results_root(c):
    return ROOT/c['result_directory']


def data_manifest(c):
    return baseline.data_manifest(baseline_settings(c))


def selected_params(c, kind):
    return baseline.selected_params(baseline_settings(c), kind)


def study_identity(c):
    return protocol_digest({'schema': 'security_sweep_v2',
        'baseline_study': baseline.study_identity(baseline_settings(c)),
        'training_subset': c['training_subset'], 'server_knowledge': SERVER_KNOWLEDGE,
        'server_bound_policy': c['security']['bound_policy'],
        'code': {name: digest_file(ROOT/name) for name in
                 ('robustness_workflow.py', 'security_data.py', 'security_training.py', 'security_aggregators.py')}})


def attack_parameters(c, attack):
    if attack == 'scaled_sign_flip':
        return {'scale': float(c['security']['sign_flip_scale'])}
    if attack == 'model_replacement':
        return dict(c['security']['model_replacement'])
    if attack == 'label_flip_attack_to_benign':
        return {'source': 'Attack', 'target': 'Benign', 'fraction_of_attack_rows': 1.}
    raise ValueError(attack)


def fit_identity(c, kind, params, method, attack, seed, count, clip_norm=None):
    return protocol_digest({'study': study_identity(c), 'model': kind, 'params': params,
        'scenario': method, 'attack': attack, 'attack_parameters': attack_parameters(c, attack),
        'seed': seed, 'malicious_count': count,
        'byzantine_bound': bound_for_count(c['security'], count, 15),
        'clip_norm': clip_norm if method == 'clipped_fedavg' else None})


def cases(c, models=None, scenarios=None, attacks=None, seeds=None, malicious_counts=None):
    models = list(c['models'] if models is None else models)
    methods = list(c['final_scenarios'] if scenarios is None else scenarios)
    attacks = list(c['security']['attacks'] if attacks is None else attacks)
    seeds = list(c['experiment_seeds'] if seeds is None else seeds)
    counts = list(c['security']['malicious_client_counts'] if malicious_counts is None else malicious_counts)
    for values, allowed in [(models, c['models']), (methods, METHODS), (attacks, ATTACKS),
                            (seeds, c['experiment_seeds']), (counts, c['security']['malicious_client_counts'])]:
        if not values or len(set(values)) != len(values) or set(values)-set(allowed):
            raise ValueError('Selection must be a nonempty subset of the configured experiment grid.')
    return [{'model': kind, 'scenario': method, 'attack': attack, 'seed': seed,
             'malicious_count': count, 'malicious_fraction': count/15}
            for kind in models for seed in seeds for method in methods for attack in attacks for count in counts]


def case_path(c, case):
    return (results_root(c)/'binary'/case['model']/f'seed_{case["seed"]}'/
            case['scenario']/case['attack']/f'm_{case["malicious_count"]:02d}')


def budget(config_path=None):
    c = settings(config_path)
    count = len(cases(c))
    return {'workflow': c['workflow'], 'clients': 15, 'models': c['models'],
            'methods': c['final_scenarios'], 'attacks': c['security']['attacks'],
            'seeds': c['experiment_seeds'], 'malicious_client_counts': c['security']['malicious_client_counts'],
            'malicious_fractions': [n/15 for n in c['security']['malicious_client_counts']],
            'rounds': c['rounds'], 'local_epochs': c['local_epochs'],
            'bound_policy': c['security']['bound_policy'], 'server_knowledge': SERVER_KNOWLEDGE,
            'bound_schedule': bound_schedule(c),
            'control': 'attacked FedAvg matched on model, attack, malicious count and seed',
            'clean_fits': 0, 'final_fits': count, 'new_tuning_fits': 0,
            'data_partition_seed': 42, 'excluded_fit_samples': c['training_subset']['excluded_samples'],
            'result_directory': str(results_root(c))}


def bound_schedule(c, malicious_counts=None):
    counts = c['security']['malicious_client_counts'] if malicious_counts is None else malicious_counts
    return [{'malicious_clients': count, 'total_clients': 15, 'actual_percent': 100*count/15,
             'byzantine_bound': bound_for_count(c['security'], count, 15),
             'trim_each_tail': count, 'trimmed_mean_retained': 15-2*count,
             'krum_neighbors': 15-count-2} for count in counts]


def prepare(config_path=None):
    from security_data import prepare_view
    c = settings(config_path)
    for kind in c['models']:
        selected_params(c, kind)
    base = baseline_settings(c)
    return prepare_view(baseline.run_root(base)/'prepared', data_manifest(c), run_root(c)/'training_view',
                        c['training_subset']['excluded_samples'], c['training_subset']['exclusion_seed'])


def _fit(c, case, view):
    from runtime import tf
    from models import make_model
    from security_training import SecurityTrainer, replacement_scale
    kind, method, attack, seed, count = (case[key] for key in
                                        ('model', 'scenario', 'attack', 'seed', 'malicious_count'))
    bound = bound_for_count(c['security'], count, 15)
    chosen = selected_params(c, kind)
    params, clip = chosen['params'], chosen['clip_norm']
    expected = fit_identity(c, kind, params, method, attack, seed, count, clip)
    destination = case_path(c, case)
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination/'result.json'
    if marker.exists():
        result = json.loads(marker.read_text(encoding='utf-8'))
        if result['identity'] != expected:
            raise ValueError(f'Stale experiment result: {marker}')
        if not (destination/'model.weights.h5').is_file():
            raise ValueError(f'Completed result has no weights: {marker}')
        print('REUSE', case, flush=True)
        return result
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = make_model(kind, params, 'binary', seed)
    initial_hash = hashlib.sha256(b''.join(v.tobytes() for v in model.get_weights())).hexdigest()
    names = list(view['clients'])
    sizes = [view['clients'][name]['fit_rows'] for name in names]
    malicious = malicious_clients(names, seed, count)
    data = run_root(c)/'training_view/clients'
    datasets = [baseline.records(data, [name], 'binary', params['batch_size'], c['local_epochs'], seed+i,
                 poison=attack in ('label_flip_attack_to_benign', 'model_replacement') and name in malicious)
                for i, name in enumerate(names)]
    trainer = SecurityTrainer(model, c, kind, params, names, sizes, seed)
    base = baseline_settings(c)
    history, seconds, aggregation_seconds = [], 0., 0.
    for number in range(1, c['rounds']+1):
        audit = trainer.round(datasets, method, malicious, attack, clip)
        seconds += audit['client_train_seconds']+audit['aggregation_seconds']
        aggregation_seconds += audit['aggregation_seconds']
        evaluation = baseline.evaluate(model, base, 'binary', 'validation')
        history.append({'round': number, 'train_seconds': seconds, 'aggregation': audit, 'validation': evaluation})
        dump(destination/'history.json', history)
        print(f'{kind}/{method}/{attack}/m={count}/seed={seed}: round {number}/{c["rounds"]}; '
              f'validation MCC={evaluation["pooled"]["mcc"]:.5f}; train={seconds:.1f}s', flush=True)
    pending = destination/'model.pending.weights.h5'
    model.save_weights(str(pending))
    pending.replace(destination/'model.weights.h5')
    mal_rows = sum(size for name, size in zip(names, sizes) if name in malicious)
    result = {**case, 'identity': expected, 'study_identity': study_identity(c), 'mode': 'test', 'task': 'binary',
              'params': params, 'initial_weights_sha256': initial_hash, 'completed_steps': len(history),
              'client_count': len(names), 'malicious_clients': malicious, 'malicious_fit_rows': mal_rows,
              'total_fit_rows': sum(sizes), 'malicious_fit_fraction': mal_rows/sum(sizes),
              'byzantine_bound': bound, 'bound_policy': BOUND_POLICY, 'server_knowledge': SERVER_KNOWLEDGE,
              'within_assumed_byzantine_bound': count <= bound,
              'trim_each_tail': audit.get('trim_each_tail'),
              'retained_per_coordinate': audit.get('retained_per_coordinate'),
              'krum_neighbors': audit.get('krum_neighbors'),
              'attack_parameters': attack_parameters(c, attack),
              'replacement_scale': replacement_scale(names, sizes, malicious) if attack == 'model_replacement' else None,
              'clip_norm': clip if method == 'clipped_fedavg' else None,
              'client_weighting': 'number_of_examples' if method in (BASELINE, 'clipped_fedavg') else None,
              'training_view_identity': view['identity'], 'excluded_fit_samples': view['excluded_samples'],
              'train_seconds': seconds, 'aggregation_seconds': aggregation_seconds,
              'checkpoint_selection': 'final_round', 'evaluation_split': 'test',
              'test_evaluated': True, 'test_used_for_selection': False,
              'evaluation': baseline.evaluate(model, base, 'binary', 'test', destination)}
    dump(marker, result)
    return result


def run_experiments(model, config_path=None, scenarios=None, task='binary', attacks=None,
                    seeds=None, malicious_counts=None):
    from process_runner import execute
    if task != 'binary':
        raise ValueError('Only binary IDS is enabled.')
    c = settings(config_path)
    selected = cases(c, models=[model], scenarios=scenarios, attacks=attacks,
                     seeds=seeds, malicious_counts=malicious_counts)
    prepare(config_path)
    folder = results_root(c)/'jobs'
    folder.mkdir(parents=True, exist_ok=True)
    label = protocol_digest(selected)[:16]
    job = folder/f'{model}_{label}.json'
    dump(job, {'config_path': c['_config_path'], 'study_identity': study_identity(c), 'cases': selected})
    execute([sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--job', str(job)], job.with_suffix('.log'))
    return report(config_path)


def report(config_path=None):
    c = settings(config_path)
    folder = results_root(c)
    folder.mkdir(parents=True, exist_ok=True)
    rows, per_class, attacks, learning, times, states = [], [], [], [], [], []
    identity = study_identity(c)
    for case in cases(c):
        state_case = {**case, 'byzantine_bound': bound_for_count(c['security'], case['malicious_count'], 15),
                      'bound_policy': c['security']['bound_policy']}
        path = case_path(c, case)/'result.json'
        if not path.exists():
            states.append({**state_case, 'status': 'pending'})
            continue
        result = json.loads(path.read_text(encoding='utf-8'))
        chosen = selected_params(c, case['model'])
        expected = fit_identity(c, case['model'], chosen['params'], case['scenario'], case['attack'],
                                case['seed'], case['malicious_count'], chosen['clip_norm'])
        if result['identity'] != expected:
            raise ValueError(f'Stale experiment result: {path}')
        states.append({**state_case, 'status': 'complete'})
        prefix = {**case, 'malicious_fit_fraction': result['malicious_fit_fraction'],
                  'byzantine_bound': result['byzantine_bound'],
                  'bound_policy': result['bound_policy'], 'server_knowledge': result['server_knowledge'],
                  'trim_each_tail': result['trim_each_tail'],
                  'retained_per_coordinate': result['retained_per_coordinate'],
                  'krum_neighbors': result['krum_neighbors'],
                  'within_assumed_byzantine_bound': result['within_assumed_byzantine_bound'],
                  'attack_scale': result['attack_parameters'].get('scale'),
                  'replacement_scale': result['replacement_scale']}
        for target, metrics in {**result['evaluation']['datasets'], 'pooled': result['evaluation']['pooled']}.items():
            rows.append({**prefix, 'test_client': target,
                         **{key: value for key, value in metrics.items() if not isinstance(value, (dict, list))}})
            per_class.extend({**prefix, 'test_client': target, 'class': label, **value}
                             for label, value in metrics['per_class'].items())
        attacks.extend({**prefix, **values} for values in result['evaluation']['attack_detection_rates'])
        times.append({**prefix, **{key: result[key] for key in
                     ('train_seconds', 'aggregation_seconds', 'completed_steps')}})
        history = json.loads((path.parent/'history.json').read_text(encoding='utf-8'))
        for row in history:
            learning.append({**prefix, 'round': row['round'], 'train_seconds': row['train_seconds'],
                             **{key: row['validation']['pooled'].get(key) for key in METRICS}})
    status = pd.DataFrame(states)
    status.to_csv(folder/'execution_status.csv', index=False)
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(columns=[*cases(c)[0], 'byzantine_bound', 'bound_policy', 'server_knowledge',
            'trim_each_tail', 'retained_per_coordinate', 'krum_neighbors',
            'within_assumed_byzantine_bound', 'test_client', *METRICS])
    frame.to_csv(folder/'all_evaluations.csv', index=False)
    pooled = frame[frame['test_client'].eq('pooled')]
    pooled.to_csv(folder/'pooled_evaluations.csv', index=False)
    pd.DataFrame(per_class).to_csv(folder/'per_class_metrics.csv', index=False)
    pd.DataFrame(attacks).to_csv(folder/'attack_detection_rates.csv', index=False)
    pd.DataFrame(times).to_csv(folder/'training_times.csv', index=False)
    pd.DataFrame(learning).to_csv(folder/'validation_learning.csv', index=False)
    if not frame.empty:
        keys = ['model', 'attack', 'malicious_count', 'seed', 'test_client']
        control = frame[frame['scenario'].eq(BASELINE)][keys+list(METRICS)]
        pairs = frame.merge(control, on=keys, suffixes=('', '_fedavg'), validate='many_to_one')
        pairs = pairs[~pairs['scenario'].eq(BASELINE)].copy()
        for metric in METRICS:
            pairs[metric+'_minus_fedavg'] = pairs[metric]-pairs[metric+'_fedavg']
        pairs.to_csv(folder/'paired_vs_fedavg.csv', index=False)
        summary = []
        for key, group in pooled.groupby(['model', 'scenario', 'attack', 'malicious_count']):
            row = dict(zip(['model', 'scenario', 'attack', 'malicious_count'], key))
            row.update(seeds_completed=len(group), seeds_expected=len(c['experiment_seeds']))
            for metric in METRICS:
                values = group[metric].dropna()
                row[metric+'_mean'] = float(values.mean()) if len(values) else None
                row[metric+'_std'] = float(values.std(ddof=1)) if len(values) > 1 else None
            summary.append(row)
        pd.DataFrame(summary).to_csv(folder/'seed_summary.csv', index=False)
    else:
        pd.DataFrame(columns=['model', 'scenario', 'attack', 'malicious_count', 'seed', 'test_client']).to_csv(
            folder/'paired_vs_fedavg.csv', index=False)
        pd.DataFrame(columns=['model', 'scenario', 'attack', 'malicious_count', 'seeds_completed']).to_csv(
            folder/'seed_summary.csv', index=False)
    dump(folder/'progress.json', {'study_identity': identity, 'planned_fits': len(states),
         'completed_fits': int(status['status'].eq('complete').sum()),
         'pending_fits': int(status['status'].eq('pending').sum()), 'seeds': c['experiment_seeds'],
         'control': 'matched attacked FedAvg', 'clean_fits': 0,
         'bound_policy': c['security']['bound_policy'], 'server_knowledge': SERVER_KNOWLEDGE,
         'bound_schedule': bound_schedule(c),
         'single_seed': len(c['experiment_seeds']) == 1,
         'uncertainty_note': 'No between-seed uncertainty can be estimated with one seed.'})
    return frame


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    args = parser.parse_args()
    job = json.loads(Path(args.job).read_text(encoding='utf-8'))
    c = settings(job['config_path'])
    if job['study_identity'] != study_identity(c):
        raise ValueError('Job identity changed.')
    view = prepare(job['config_path'])
    from runtime import configure
    configure()
    for case in job['cases']:
        _fit(c, case, view)
    report(job['config_path'])
