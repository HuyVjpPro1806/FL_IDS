"""Clean Centralized/FedAvg comparison, with a separate robustness notebook profile."""
import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from common import ROOT, SPLITS, dump, digest_file, protocol_digest
from models import MODEL_KINDS, make_model, adam
from aggregators import BASELINE, DEFENSES, METHODS, malicious_clients

DEFAULT_CONFIG = ROOT/'configs/tuning.json'
ACTIVE_TASKS = ('binary',)
ATTACKS = ('clean', 'label_flip_attack_to_benign', 'sign_flip', 'scaled_sign_flip')


def settings(path=None):
    path = Path(path or DEFAULT_CONFIG).resolve()
    c = json.loads(path.read_text(encoding='utf-8-sig'))
    if 'extends' in c:
        base_path = ROOT/c.pop('extends')
        baseline = json.loads(base_path.read_text(encoding='utf-8-sig'))
        baseline.update(c)
        c = baseline
    from prepare import settings_base
    names = settings_base(c)['clients']
    if c['profile'] not in ('baseline', 'robustness'):
        raise ValueError('Choose the baseline or robustness profile.')
    if c['client_optimizer'] != 'adam' or c['threshold'] != .5:
        raise ValueError('Use client Adam and the fixed binary threshold 0.5.')
    if c['tasks'] != ['binary'] or c['tuning_task'] != 'binary':
        raise ValueError('This workflow supports binary IDS.')
    if not c['models'] or set(c['models'])-set(MODEL_KINDS):
        raise ValueError('Unknown model.')
    if c['selection'] != 'mean_client_validation_f1' or c['checkpoint_selection'] != 'final_round':
        raise ValueError('Select mean client validation F1 at the final round.')
    if not 1 <= c['startup_trials'] <= c['trials_per_model']:
        raise ValueError('Invalid tuning trial budget.')
    if min(c[k] for k in ('rounds', 'local_epochs', 'baseline_epochs')) < 1:
        raise ValueError('Invalid training budget.')
    if not c['experiment_seeds'] or len(set(c['experiment_seeds'])) != len(c['experiment_seeds']):
        raise ValueError('Experiment seeds must be nonempty and unique.')
    if c['profile'] == 'baseline' and (c['experiment_seeds'] != [c['seed']]
            or c['security']['attacks'] != ['clean']
            or c['final_scenarios'] != ['centralized', BASELINE]):
        raise ValueError('The first experiment uses one seed, clean data, Centralized and FedAvg.')
    security = c['security']
    bound = security['byzantine_bound']
    if not isinstance(bound, int) or bound < 1:
        raise ValueError('The Byzantine bound must be a positive integer.')
    if c['profile'] == 'robustness' and len(names) < 4*bound+3:
        raise ValueError('Full participation must satisfy n >= 4*bound+3 for Bulyan.')
    if not 0 < security['malicious_clients'] <= bound:
        raise ValueError('Malicious-client count must be within the configured Byzantine bound.')
    if set(security['attacks'])-set(ATTACKS) or 'clean' not in security['attacks']:
        raise ValueError('Configure clean evaluation and supported poisoning scenarios.')
    if 'scaled_sign_flip' in security['attacks'] or 'sign_flip_scale' in security:
        attack_parameters(c, 'scaled_sign_flip')
    if not 0 < security['clip_quantile'] <= 1:
        raise ValueError('Invalid clipping calibration quantile.')
    for kind in c['models']:
        plan = c['model_tuning'][kind]
        expected = {'architecture', 'dropout', 'batch_size', 'client_learning_rate'}
        if kind == 'cnn':
            expected.add('kernel_size')
        if set(plan['anchor']) != expected or set(plan['search_space']) != expected:
            raise ValueError('Missing or unsupported model hyperparameters.')
        if any(v not in plan['search_space'][key] for key, v in plan['anchor'].items()):
            raise ValueError('Anchor outside search space.')
    c['_config_path'] = str(path)
    return c


def run_root(c):
    return ROOT/c['run_directory']


def results_root(c):
    return ROOT/c.get('result_directory', str(run_root(c)/'results'))


def data_manifest(c):
    from prepare import settings_base, data_identity
    path = run_root(c)/'prepared/manifest.json'
    if not path.exists():
        raise FileNotFoundError('Run prepare first.')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest['identity'] != data_identity(c, settings_base(c)):
        raise ValueError('Prepared data/config/code changed; use a fresh run_directory.')
    if list(manifest['datasets']) != settings_base(c)['clients']:
        raise ValueError('Prepared clients differ from the configured clients.')
    return manifest


def study_identity(c):
    execution_fields = {'profile', 'result_directory', 'experiment_seeds', 'final_scenarios'}
    training_settings = {k: v for k, v in c.items() if not k.startswith('_') and k not in execution_fields}
    training_settings['security'] = {k: v for k, v in c['security'].items()
                                     if k not in ('attacks', 'sign_flip_scale')}
    return protocol_digest({'settings': training_settings,
        'data': data_manifest(c)['identity'], 'code': {name: digest_file(ROOT/name) for name in
        ('notebook_workflow.py', 'federated_training.py', 'aggregators.py', 'models.py', 'metrics.py', 'runtime.py')}})


def attack_parameters(c, attack):
    if attack == 'scaled_sign_flip':
        from federated_training import scaled_sign_flip_scale
        return {'scale': scaled_sign_flip_scale(c)}
    return {}


def fit_identity(c, kind, params, scenario, attack, seed, mode, clip_norm=None, study=None):
    payload = {'study': study or study_identity(c), 'model': kind, 'params': params,
               'mode': mode, 'scenario': scenario, 'attack': attack, 'seed': seed,
               'clip_norm': clip_norm if scenario == 'clipped_fedavg' else None}
    parameters = attack_parameters(c, attack)
    if parameters:
        payload['attack_parameters'] = parameters
    return protocol_digest(payload)


def client_weights(c, weighting='number_of_examples'):
    if weighting != 'number_of_examples':
        raise ValueError(weighting)
    sizes = {name: info['fit_rows'] for name, info in data_manifest(c)['datasets'].items()}
    return {name: count/sum(sizes.values()) for name, count in sizes.items()}


def budget(config_path=None):
    from prepare import settings_base
    c = settings(config_path)
    names = settings_base(c)['clients']
    result = {'models': c['models'], 'clients': len(names), 'rounds': c['rounds'],
        'local_epochs': c['local_epochs'], 'trials_per_model': c['trials_per_model'],
        'total_tuning_fits': len(c['models'])*c['trials_per_model'],
        'tuning_method': BASELINE, 'selection': c['selection'],
        'checkpoint_selection': c['checkpoint_selection'], 'experiment_seeds': c['experiment_seeds'],
        'baseline': BASELINE, 'additional_methods': list(DEFENSES),
        'profile': c['profile'], 'security': c['security'], 'run_directory': c['run_directory'],
        'final_scenarios': c['final_scenarios'], 'result_directory': str(results_root(c)),
        'final_fits_per_model': sum(1 if method == 'centralized' else len(c['security']['attacks'])
                                    for method in c['final_scenarios'])*len(c['experiment_seeds']),
        'final_fedavg_fits_per_model': len(c['experiment_seeds'])*len(c['security']['attacks']),
        'additional_fits_per_model': len(DEFENSES)*len(c['experiment_seeds'])*len(c['security']['attacks']),
        'trial_1': {kind: c['model_tuning'][kind]['anchor'] for kind in c['models']}}
    if c['profile'] == 'baseline':
        for name in ('security', 'additional_methods', 'additional_fits_per_model'):
            result.pop(name)
    return result


def tuning_tasks(c, requested='binary'):
    if requested != 'binary':
        raise ValueError('Disabled task.')
    return ['binary']


def prepare_validation(config_path=None):
    from prepare import prepare
    return prepare(config_path)


def split_table(config_path=None):
    manifest = data_manifest(settings(config_path))
    return pd.DataFrame([{'client': name, 'split': part, **info['splits'][part]}
                         for name, info in manifest['datasets'].items() for part in SPLITS])


def records(folder, names, task, batch, epochs=1, seed=42, poison=False):
    from runtime import tf
    xs = [str(Path(folder)/name/'fit_x.bin') for name in names]
    ys = [str(Path(folder)/name/f'fit_y_{task}.bin') for name in names]
    count = sum(Path(p).stat().st_size//156 for p in xs)
    features = tf.data.FixedLengthRecordDataset(xs, record_bytes=156, buffer_size=8*1024*1024)
    targets = tf.data.FixedLengthRecordDataset(ys, record_bytes=4, buffer_size=1024*1024)
    dataset = tf.data.Dataset.zip((features, targets))

    def decode(x, y):
        x = tf.ensure_shape(tf.io.decode_raw(x, tf.float32), [None, 39])
        y = tf.cast(tf.reshape(tf.io.decode_raw(y, tf.int32), [-1, 1]), tf.float32)
        if poison:
            y = tf.zeros_like(y)
        return x, y

    options = tf.data.Options()
    options.experimental_deterministic = True
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return (dataset.shuffle(min(count, 100000), seed=seed, reshuffle_each_iteration=True).batch(batch)
            .map(decode, num_parallel_calls=1, deterministic=True).repeat(epochs).prefetch(1).with_options(options))


def predictions(model, x, task='binary'):
    return np.concatenate([model(x[i:i+4096], training=False).numpy().reshape(-1)
                           for i in range(0, len(x), 4096)])


def evaluate(model, c, task, split, destination=None):
    from prepare import load_partition
    from metrics import classification_metrics
    manifest = data_manifest(c)
    per_client, all_y, all_scores, attacks = {}, [], [], []
    for name in manifest['datasets']:
        x, y = load_partition(run_root(c)/'prepared', name, split, task)
        scores = predictions(model, x, task)
        per_client[name] = classification_metrics(y, scores, task)
        all_y.append(np.asarray(y))
        all_scores.append(scores)
        pred = scores >= .5
        with np.load(run_root(c)/'prepared'/name/f'{split}_meta.npz') as metadata:
            if destination is not None:
                np.savez_compressed(Path(destination)/f'{name}_{split}_predictions.npz',
                                    y=y, scores=scores, row_id=metadata['row_id'])
            for code in np.unique(metadata['attack_code'][metadata['y_binary'] == 1]):
                mask = metadata['attack_code'] == code
                clear = mask & ~metadata['attack_metadata_ambiguous']
                attacks.append({'client': name, 'traffic_attack': manifest['source']['attack_vocabulary'][int(code)],
                    'support': int(mask.sum()), 'detected': int(pred[mask].sum()),
                    'detection_recall': float(pred[mask].mean()),
                    'unambiguous_support': int(clear.sum()),
                    'unambiguous_detected': int(pred[clear].sum())})
    pooled = classification_metrics(np.concatenate(all_y), np.concatenate(all_scores), task)
    return {'datasets': per_client, 'pooled': pooled, 'attack_detection_rates': attacks}


def validation_rank(evaluation):
    values = list(evaluation['datasets'].values())
    fars = [v['far'] for v in values if v['far'] is not None]
    return [float(np.mean([v['f1'] for v in values])), min(v['f1'] for v in values),
            float(np.mean([v['recall'] for v in values])), -float(np.mean(fars)) if fars else 0.]


def validation_loss(model, c, task, names):
    from prepare import load_partition
    total = count = 0
    for name in names:
        x, y = load_partition(run_root(c)/'prepared', name, 'validation', task)
        scores = np.clip(predictions(model, x).astype(float), 1e-7, 1-1e-7)
        total += float((-y*np.log(scores)-(1-y)*np.log1p(-scores)).sum())
        count += len(y)
    return total/count


def _fit(c, kind, params, scenario, attack, seed, mode, destination, identity, clip_norm=None):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination/'result.json'
    if marker.exists():
        result = json.loads(marker.read_text(encoding='utf-8'))
        if result['identity'] != identity:
            raise ValueError('Completed run identity differs.')
        print(f'REUSE {kind}/{seed}/{scenario}/{attack}', flush=True)
        return result
    from runtime import tf
    from federated_training import FederatedTrainer, training_step
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = make_model(kind, params, 'binary', seed)
    initial_hash = hashlib.sha256(b''.join(v.tobytes() for v in model.get_weights())).hexdigest()
    manifest = data_manifest(c)
    names = list(manifest['datasets'])
    sizes = [manifest['datasets'][name]['fit_rows'] for name in names]
    malicious = malicious_clients(names, seed, c['security']['malicious_clients']) if attack != 'clean' else []
    data = run_root(c)/'prepared'
    history, seconds, aggregation_seconds, selected_epoch = [], 0., 0., None
    if scenario == 'centralized':
        optimizer = adam(params['client_learning_rate'], c)
        step = training_step(model, optimizer)
        dataset = records(data, names, 'binary', params['batch_size'], seed=seed)
        best_loss, best_weights, wait = float('inf'), None, 0
        for epoch in range(1, c['baseline_epochs']+1):
            start = time.monotonic()
            for x, y in dataset:
                step(x, y)
            seconds += time.monotonic()-start
            loss = validation_loss(model, c, 'binary', names)
            history.append({'epoch': epoch, 'val_loss': loss, 'train_seconds': seconds})
            dump(destination/'history.json', history)
            if loss < best_loss-c['early_stopping']['min_delta']:
                best_loss, best_weights, wait, selected_epoch = loss, model.get_weights(), 0, epoch
            else:
                wait += 1
            print(f'{kind}/centralized/{seed}: epoch {epoch}; validation loss={loss:.6f}', flush=True)
            if wait >= c['early_stopping']['patience']:
                break
        model.set_weights(best_weights)
    else:
        datasets = [records(data, [name], 'binary', params['batch_size'], c['local_epochs'], seed+i,
                            poison=attack == 'label_flip_attack_to_benign' and name in malicious)
                    for i, name in enumerate(names)]
        trainer = FederatedTrainer(model, c, kind, params, names, sizes, seed)
        for number in range(1, c['rounds']+1):
            audit = trainer.round(datasets, scenario, malicious, attack, clip_norm)
            seconds += audit['client_train_seconds']+audit['aggregation_seconds']
            aggregation_seconds += audit['aggregation_seconds']
            evaluation = evaluate(model, c, 'binary', 'validation')
            record = {'round': number, 'train_seconds': seconds, 'aggregation': audit, 'validation': evaluation}
            history.append(record)
            dump(destination/'history.json', history)
            print(f'{kind}/{scenario}/{attack}/seed={seed}: round {number}/{c["rounds"]}; '
                  f'validation mean F1={validation_rank(evaluation)[0]:.5f}; '
                  f'pooled F1={evaluation["pooled"]["f1"]:.5f}; train={seconds:.1f}s', flush=True)
        del trainer, datasets
    pending = destination/'model.pending.weights.h5'
    model.save_weights(str(pending))
    pending.replace(destination/'model.weights.h5')
    result = {'identity': identity, 'task': 'binary', 'model': kind, 'scenario': scenario,
        'attack': attack, 'seed': seed, 'mode': mode, 'params': params,
        'client_weighting': 'number_of_examples' if scenario in (BASELINE, 'clipped_fedavg') else None,
        'initial_weights_sha256': initial_hash, 'train_seconds': seconds,
        'aggregation_seconds': aggregation_seconds, 'completed_steps': len(history),
        'selected_epoch': selected_epoch, 'clip_norm': clip_norm,
        'malicious_clients': malicious, 'malicious_fit_rows': sum(manifest['datasets'][n]['fit_rows'] for n in malicious),
        'total_fit_rows': sum(sizes), 'byzantine_bound': c['security']['byzantine_bound'],
        'checkpoint_selection': 'minimum_validation_loss' if scenario == 'centralized' else 'final_round',
        'evaluation': evaluate(model, c, 'binary', 'validation' if mode == 'validation' else 'test', destination),
        'evaluation_split': 'validation' if mode == 'validation' else 'test',
        'test_evaluated': mode == 'test', 'test_used_for_selection': False}
    if attack == 'scaled_sign_flip':
        result['attack_parameters'] = attack_parameters(c, attack)
    dump(marker, result)
    return result


def _execute(args, log=None, own_group=True):
    from process_runner import execute
    return execute([sys.executable, '-u', '-B', str(Path(__file__).resolve()), *map(str, args)], log, own_group)


def _job(c, kind, params, mode, folder, scenarios, attacks, seeds, clip_norm=None):
    identity = study_identity(c)
    job = {'study_identity': identity, 'model': kind, 'params': params, 'mode': mode,
           'destination': str(folder), 'config_path': c['_config_path'], 'scenarios': scenarios,
           'attacks': attacks, 'seeds': seeds, 'clip_norm': clip_norm}
    dump(folder/'job.json', job)
    return job


def suite(job_path):
    from runtime import configure
    job = json.loads(Path(job_path).read_text(encoding='utf-8'))
    c = settings(job['config_path'])
    if job['study_identity'] != study_identity(c):
        raise ValueError('Job identity changed.')
    hardware = configure()
    results = []
    for seed in job['seeds']:
        for scenario in job['scenarios']:
            attacks = ['clean'] if scenario == 'centralized' else job['attacks']
            for attack in attacks:
                identity = fit_identity(c, job['model'], job['params'], scenario, attack, seed,
                                        job['mode'], job['clip_norm'], study=job['study_identity'])
                folder = Path(job['destination'])/f'seed_{seed}'/scenario/attack
                results.append(_fit(c, job['model'], job['params'], scenario, attack, seed, job['mode'],
                                    folder, identity, job['clip_norm'] if scenario == 'clipped_fedavg' else None))
    output = {'study_identity': job['study_identity'], 'model': job['model'], 'params': job['params'],
              'mode': job['mode'], 'hardware': hardware, 'test_evaluated': job['mode'] == 'test'}
    if job['mode'] == 'validation':
        if len(results) != 1 or results[0]['scenario'] != BASELINE or results[0]['attack'] != 'clean':
            raise ValueError('Tuning uses one clean FedAvg fit per trial.')
        output['rank'] = validation_rank(results[0]['evaluation'])
    dump(Path(job['destination'])/'result.json', output)


def _write_best(c, kind, study):
    import optuna
    folder = run_root(c)/'tuning/binary'/kind
    results = []
    for trial in study.trials:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            result = json.loads((folder/f'trial_{trial.number:03d}/result.json').read_text(encoding='utf-8'))
            results.append((trial.number, result))
    pd.DataFrame([{'trial': n, 'score': r['rank'][0], 'minimum_client_f1': r['rank'][1], **r['params']}
                  for n, r in results]).to_csv(folder/'trials.csv', index=False)
    if not results:
        return {'completed_trials': 0, 'required_trials': c['trials_per_model']}
    number, result = max(results, key=lambda pair: tuple(pair[1]['rank']))
    history_path = folder/f'trial_{number:03d}'/f'seed_{c["seed"]}'/BASELINE/'clean/history.json'
    history = json.loads(history_path.read_text(encoding='utf-8'))
    norms = [norm for row in history for norm in row['aggregation']['update_norms']]
    clip_norm = float(np.quantile(norms, c['security']['clip_quantile']))
    if clip_norm <= 0:
        raise ValueError('Clean training updates have zero norm; inspect tuning before clipping.')
    ready = len(results) >= c['trials_per_model']
    chosen = {'study_identity': study_identity(c), 'task': 'binary', 'model': kind, 'trial': number,
              'params': result['params'], 'rank': result['rank'], 'completed_trials': len(results),
              'required_trials': c['trials_per_model'], 'ready_for_final': ready,
              'test_used_for_selection': False, 'tuning_scenario': BASELINE,
              'objective': c['selection'], 'clip_norm': clip_norm,
              'clip_calibration': {'source': str(history_path.relative_to(ROOT)),
                  'quantile': c['security']['clip_quantile'], 'training_update_norms': len(norms)}}
    dump(folder/('best_params.json' if ready else 'current_best.json'), chosen)
    return chosen


def _tune(c, kind, max_new):
    import optuna
    folder = run_root(c)/'tuning/binary'/kind
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder/'protocol.json'
    identity = study_identity(c)
    if marker.exists() and json.loads(marker.read_text(encoding='utf-8'))['identity'] != identity:
        raise ValueError('Study changed; choose a fresh run_directory.')
    dump(marker, {'identity': identity, 'budget': budget(c['_config_path'])})
    sampler_path = folder/'sampler.pkl'
    if sampler_path.exists():
        with sampler_path.open('rb') as stream:
            sampler = pickle.load(stream)
    else:
        sampler = optuna.samplers.TPESampler(seed=c['seed'], n_startup_trials=c['startup_trials'])
    study = optuna.create_study(study_name=f'binary_{kind}', direction='maximize', sampler=sampler,
                               storage='sqlite:///'+str((folder/'study.sqlite3').resolve()), load_if_exists=True)
    plan = c['model_tuning'][kind]
    if not study.trials:
        study.enqueue_trial(plan['anchor'])
    count = 0
    while sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) < c['trials_per_model']:
        if max_new is not None and count >= max_new:
            break
        pending = next((t for t in study.trials if t.state == optuna.trial.TrialState.RUNNING), None)
        if pending is not None:
            if set(pending.params) != set(plan['search_space']):
                study.tell(pending.number, state=optuna.trial.TrialState.FAIL)
                continue
            number, params = pending.number, pending.params
        else:
            trial = study.ask()
            number = trial.number
            params = {key: trial.suggest_categorical(key, values) for key, values in plan['search_space'].items()}
            with sampler_path.open('wb') as stream:
                pickle.dump(study.sampler, stream)
            if any(t.state == optuna.trial.TrialState.COMPLETE and t.params == params for t in study.trials):
                study.tell(number, state=optuna.trial.TrialState.PRUNED)
                continue
        target = folder/f'trial_{number:03d}'
        _job(c, kind, params, 'validation', target, [BASELINE], ['clean'], [c['seed']])
        print(f'TUNE {kind} trial {number}: {params}', flush=True)
        _execute(['suite', '--job', target/'job.json'], target/'train.log', own_group=False)
        result = json.loads((target/'result.json').read_text(encoding='utf-8'))
        if result['test_evaluated']:
            raise ValueError('Tuning cannot evaluate test.')
        study.tell(number, result['rank'][0])
        count += 1
        _write_best(c, kind, study)
    return _write_best(c, kind, study)


def tune(model, config_path=None, max_new_evaluations=None, task='binary'):
    c = settings(config_path)
    if model not in c['models'] or task != 'binary':
        raise ValueError('Disabled model/task.')
    args = ['tune', '--config', c['_config_path'], '--model', model]
    if max_new_evaluations is not None:
        if max_new_evaluations < 1:
            raise ValueError('max_new_evaluations must be positive.')
        args += ['--max-new', max_new_evaluations]
    _execute(args)
    folder = run_root(c)/'tuning/binary'/model
    path = folder/'best_params.json'
    if not path.exists():
        path = folder/'current_best.json'
    return json.loads(path.read_text(encoding='utf-8'))


def selected_params(c, kind, task='binary'):
    path = run_root(c)/'tuning'/task/kind/'best_params.json'
    if not path.exists():
        raise RuntimeError(f'Complete tuning for {task}/{kind} first.')
    chosen = json.loads(path.read_text(encoding='utf-8'))
    if (chosen['study_identity'] != study_identity(c) or not chosen['ready_for_final']
            or chosen['test_used_for_selection'] or chosen['task'] != task or chosen['model'] != kind):
        raise ValueError('Selected parameters no longer match this study.')
    return chosen


def _final(c, kind, scenarios, attacks, seeds):
    chosen = selected_params(c, kind)
    folder = results_root(c)/'binary'/kind
    _job(c, kind, chosen['params'], 'test', folder, scenarios, attacks, seeds, chosen['clip_norm'])
    dump(folder/'selection.json', chosen)
    _execute(['suite', '--job', folder/'job.json'], folder/'train.log', own_group=False)


def run_experiments(model, config_path=None, scenarios=None, task='binary', attacks=None, seeds=None):
    c = settings(config_path)
    if task != 'binary' or model not in c['models']:
        raise ValueError('Disabled model/task.')
    scenarios = list(c['final_scenarios'] if scenarios is None else scenarios)
    attacks = list(c['security']['attacks'] if attacks is None else attacks)
    seeds = list(c['experiment_seeds'] if seeds is None else seeds)
    if not scenarios or set(scenarios)-{*METHODS, 'centralized'}:
        raise ValueError('Unknown experiment scenario.')
    if not attacks or set(attacks)-set(ATTACKS) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Invalid attack scenarios or seeds.')
    if c['profile'] == 'baseline' and (attacks != ['clean'] or seeds != [c['seed']]
            or set(scenarios)-{'centralized', BASELINE}):
        raise ValueError('Use configs/robustness.json for repetitions and poisoning experiments.')
    selected_params(c, model)
    _execute(['final', '--config', c['_config_path'], '--model', model,
              '--scenarios', ','.join(scenarios), '--attacks', ','.join(attacks),
              '--seeds', ','.join(map(str, seeds))])
    return report(config_path)


def tuning_table(model, config_path=None, task='binary'):
    path = run_root(settings(config_path))/'tuning'/task/model/'trials.csv'
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def report(config_path=None):
    c = settings(config_path)
    directory = results_root(c)
    identity = study_identity(c)
    rows, per_class, attacks, confusion, times, learning = [], [], [], [], [], []
    for path in sorted(directory.glob('binary/*/seed_*/*/*/result.json')):
        result = json.loads(path.read_text(encoding='utf-8'))
        if result['mode'] != 'test' or result['scenario'] not in (*METHODS, 'centralized'):
            continue
        chosen = selected_params(c, result['model'])
        expected = fit_identity(c, result['model'], chosen['params'], result['scenario'],
                                result['attack'], result['seed'], 'test', chosen['clip_norm'], study=identity)
        if result['identity'] != expected:
            raise ValueError(f'Stale result: {path}')
        prefix = {key: result[key] for key in ('task', 'model', 'scenario', 'attack', 'seed')}
        prefix['attack_scale'] = result.get('attack_parameters', {}).get('scale')
        for target, values in {**result['evaluation']['datasets'], 'pooled': result['evaluation']['pooled']}.items():
            rows.append({**prefix, 'test_client': target,
                         **{key: value for key, value in values.items() if not isinstance(value, (dict, list))}})
            per_class.extend({**prefix, 'test_client': target, 'class': label, **value}
                             for label, value in values['per_class'].items())
            confusion.append({**prefix, 'test_client': target, 'matrix': values['confusion_matrix']})
        attacks.extend({**prefix, **row} for row in result['evaluation']['attack_detection_rates'])
        times.append({**prefix, 'train_seconds': result['train_seconds'],
            'aggregation_seconds': result['aggregation_seconds'],
            'malicious_fit_fraction': result['malicious_fit_rows']/result['total_fit_rows'],
            'malicious_clients': ','.join(result['malicious_clients'])})
        history = json.loads((path.parent/'history.json').read_text(encoding='utf-8'))
        for record in history:
            if 'round' not in record:
                continue
            for target, values in {**record['validation']['datasets'], 'pooled': record['validation']['pooled']}.items():
                learning.append({**prefix, 'round': record['round'], 'client': target,
                    **{key: values[key] for key in ('accuracy', 'f1', 'macro_f1', 'recall', 'far', 'fnr', 'mcc')}})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(directory/'all_evaluations.csv', index=False)
    pd.DataFrame(per_class).to_csv(directory/'per_class_metrics.csv', index=False)
    attack_frame = pd.DataFrame(attacks)
    attack_frame.to_csv(directory/'attack_detection_rates.csv', index=False)
    if not attack_frame.empty:
        pooled_attacks = attack_frame.groupby(['model', 'scenario', 'attack', 'seed', 'traffic_attack'])[
            ['support', 'detected', 'unambiguous_support', 'unambiguous_detected']].sum().reset_index()
        pooled_attacks['detection_recall'] = pooled_attacks['detected']/pooled_attacks['support']
        pooled_attacks.to_csv(directory/'pooled_attack_detection_rates.csv', index=False)
    pd.DataFrame(times).to_csv(directory/'training_times.csv', index=False)
    pd.DataFrame(learning).to_csv(directory/'learning.csv', index=False)
    dump(directory/'confusion_matrices.json', confusion)
    metrics = ['accuracy', 'f1', 'macro_f1', 'recall', 'far', 'fnr', 'mcc']
    summary = frame.groupby(['model', 'scenario', 'attack', 'test_client'])[metrics].agg(['mean', 'std', 'count'])
    summary.columns = ['_'.join(column) for column in summary.columns]
    summary.reset_index().to_csv(directory/'summary.csv', index=False)
    clean = frame[frame['attack'] == 'clean']
    poisoned = frame[frame['attack'] != 'clean']
    pairs = poisoned.merge(clean, on=['model', 'scenario', 'seed', 'test_client'], suffixes=('', '_clean'))
    for metric in metrics:
        pairs[metric+'_change'] = pairs[metric]-pairs[metric+'_clean']
    pairs.to_csv(directory/'poisoning_impact.csv', index=False)
    keys = ['model', 'attack', 'seed', 'test_client']
    centralized = frame[frame['scenario'] == 'centralized']
    fedavg = frame[frame['scenario'] == BASELINE]
    comparisons = centralized.merge(fedavg, on=keys, suffixes=('_centralized', '_fedavg'))
    for metric in metrics:
        comparisons[metric+'_fl_minus_centralized'] = comparisons[metric+'_fedavg']-comparisons[metric+'_centralized']
    comparisons.to_csv(directory/'centralized_vs_fedavg.csv', index=False)
    return frame


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['tune', 'suite', 'final'])
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--model', choices=list(MODEL_KINDS))
    parser.add_argument('--max-new', type=int)
    parser.add_argument('--job')
    parser.add_argument('--scenarios')
    parser.add_argument('--attacks')
    parser.add_argument('--seeds')
    args = parser.parse_args()
    if args.action == 'suite':
        return suite(args.job)
    c = settings(args.config)
    if args.model not in c['models']:
        raise ValueError('Disabled model.')
    folder = run_root(c)
    folder.mkdir(parents=True, exist_ok=True)
    lock_path = ROOT/'runs/execution.lock'
    with (folder/'execution.lock').open('a+b') as lock, lock_path.open('a+b') as gpu_lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another experiment is using this project GPU lock.') from None
        if args.action == 'tune':
            print(json.dumps(_tune(c, args.model, args.max_new), indent=2), flush=True)
        else:
            scenarios = args.scenarios.split(',') if args.scenarios else c['final_scenarios']
            attacks = args.attacks.split(',') if args.attacks else c['security']['attacks']
            seeds = list(map(int, args.seeds.split(','))) if args.seeds else c['experiment_seeds']
            _final(c, args.model, scenarios, attacks, seeds)


if __name__ == '__main__':
    main()
