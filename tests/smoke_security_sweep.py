"""Small GPU integration test for experiment 2, never writes production fit results."""
import json
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, FEATURES, CLASS_NAMES, config, digest_file, dump
from prepare import prepare as prepare_baseline
import notebook_workflow as baseline
import robustness_workflow as workflow
from security_aggregators import METHODS, malicious_clients


def main():
    with tempfile.TemporaryDirectory(prefix='security-sweep-smoke-', dir=ROOT/'runs') as temporary:
        folder = Path(temporary)
        rng = np.random.default_rng(321)
        raw = pd.DataFrame(rng.uniform(0, 10, (6000, 39)), columns=FEATURES)
        families = np.arange(len(raw))%10
        raw['Label'] = (families != 0).astype(int)
        raw['Attack'] = [CLASS_NAMES[i] for i in families]
        raw.to_csv(folder/'source.csv', index=False)
        base = config()
        base.update(source_csv=str(folder/'source.csv'), expected_source_sha256=digest_file(folder/'source.csv'),
                    max_pool_rows=len(raw), chunksize=2000)
        base['partition']['alpha'] = 100.
        dump(folder/'base.json', base)
        c = json.loads((ROOT/'configs/tuning.json').read_text(encoding='utf-8'))
        c.update(base_config=str(folder/'base.json'), run_directory=str(folder/'baseline'),
                 split_directory=str(folder/'splits'), result_directory=str(folder/'baseline-results'),
                 rounds=2, local_epochs=1, trials_per_model=1, startup_trials=1)
        for kind in c['models']:
            c['model_tuning'][kind]['anchor']['batch_size'] = 256
            c['model_tuning'][kind]['search_space'] = {
                key: [value] for key, value in c['model_tuning'][kind]['anchor'].items()}
        dump(folder/'baseline.json', c)
        manifest = prepare_baseline(folder/'baseline.json')
        base_settings = baseline.settings(folder/'baseline.json')
        # Fixed fixture hyperparameters; this smoke test makes no tuning-quality claim.
        for kind in c['models']:
            dump(folder/'baseline/tuning/binary'/kind/'best_params.json',
                 {'study_identity': baseline.study_identity(base_settings), 'task': 'binary', 'model': kind,
                  'params': c['model_tuning'][kind]['anchor'], 'ready_for_final': True,
                  'test_used_for_selection': False, 'clip_norm': .25})
        raw_config = json.loads((ROOT/'configs/robustness.json').read_text(encoding='utf-8'))
        raw_config.update(extends=str(folder/'baseline.json'),
                          security_run_directory=str(folder/'security'), result_directory=str(folder/'results'))
        raw_config['security']['malicious_client_counts'] = [1, 6]
        raw_config['training_subset'].update(excluded_samples=30)
        dump(folder/'robust.json', raw_config)
        cfg = workflow.settings(folder/'robust.json')
        view = workflow.prepare(folder/'robust.json')
        hashes = {name: digest_file(folder/'baseline/prepared'/name/'fit_y_binary.bin')
                  for name in manifest['datasets']}
        view_hash = digest_file(folder/'security/training_view/manifest.json')
        from runtime import configure
        configure()
        completed = []
        for kind in cfg['models']:
            plan = workflow.cases(cfg, models=[kind], attacks=['model_replacement'], malicious_counts=[6])
            plan += workflow.cases(cfg, models=[kind], scenarios=['fedavg_weighted', 'median'],
                                   attacks=['label_flip_attack_to_benign', 'scaled_sign_flip'], malicious_counts=[1])
            for case in plan:
                result = workflow._fit(cfg, case, view)
                completed.append(case)
                assert result['completed_steps'] == 2
                assert result['test_evaluated'] and not result['test_used_for_selection']
                assert result['evaluation']['pooled']['samples'] == sum(
                    m['splits']['test']['rows'] for m in manifest['datasets'].values())
                assert result['byzantine_bound'] == case['malicious_count']
                assert result['bound_policy'] == 'match_malicious_count'
                assert result['server_knowledge'] == 'exact_malicious_count_not_identities'
                assert result['within_assumed_byzantine_bound']
                path = workflow.case_path(cfg, case)
                history = json.loads((path/'history.json').read_text())
                names = list(view['clients'])
                bad = malicious_clients(names, case['seed'], case['malicious_count'])
                for row in history:
                    audit = row['aggregation']
                    factor = (cfg['security']['sign_flip_scale'] if case['attack'] == 'scaled_sign_flip' else
                              result['replacement_scale'] if case['attack'] == 'model_replacement' else 1.)
                    expected = np.array(audit['local_update_norms_before_transmission'])*np.array(
                        [factor if name in bad else 1. for name in names])
                    np.testing.assert_allclose(audit['update_norms'], expected, rtol=1e-11, atol=1e-11)
                    assert audit['received_updates'] == 15
                    assert audit['byzantine_bound'] == case['malicious_count']
                    assert audit['bound_policy'] == 'match_malicious_count'
                    assert audit['within_assumed_byzantine_bound']
                    if case['scenario'] == 'trimmed_mean':
                        assert audit['trim_each_tail'] == case['malicious_count']
                        assert audit['retained_per_coordinate'] == 15-2*case['malicious_count']
                    if case['scenario'] == 'krum':
                        assert audit['krum_neighbors'] == 15-case['malicious_count']-2
            paths = [workflow.case_path(cfg, case)/'result.json' for case in plan]
            assert len({json.loads(p.read_text())['initial_weights_sha256'] for p in paths}) == 1
        assert len(completed) == 9*len(cfg['models'])
        assert view_hash == digest_file(folder/'security/training_view/manifest.json')
        assert hashes == {name: digest_file(folder/'baseline/prepared'/name/'fit_y_binary.bin') for name in hashes}
        frame = workflow.report(folder/'robust.json')
        assert len(frame) == 9*len(cfg['models'])*16
        paired = pd.read_csv(folder/'results/paired_vs_fedavg.csv')
        assert len(paired) == 6*len(cfg['models'])*16
        reused = workflow._fit(cfg, completed[0], view)
        assert reused['identity'] == json.loads((workflow.case_path(cfg, completed[0])/'result.json').read_text())['identity']
        # Exercise the public subprocess/CLI job path with a completed fit only.
        workflow.run_experiments(cfg['models'][0], folder/'robust.json', scenarios=['fedavg_weighted'],
                                 attacks=['model_replacement'], malicious_counts=[6])
        changed = deepcopy(cfg)
        changed['security']['sign_flip_scale'] = 20.
        selected = next(case for case in completed if case['attack']=='scaled_sign_flip')
        try:
            workflow._fit(changed, selected, view)
        except ValueError as error:
            assert 'Stale experiment result' in str(error)
        else:
            raise AssertionError('A different attack scale must not reuse this fit.')
        import security_plots
        files = security_plots.plot(folder/'robust.json')
        assert len(files) == 6*len(cfg['models'])
        qa = ROOT/'runs/ton_iot_15clients_security_sweep_v2/verification'
        qa.mkdir(parents=True, exist_ok=True)
        import shutil
        for path in files:
            if path.suffix == '.png':
                shutil.copy2(path, qa/('synthetic_'+path.name))
        dump(qa/'gpu_smoke.json', {'status': 'passed', 'synthetic_fits': len(completed), 'clients': 15,
             'models': cfg['models'], 'rounds': 2, 'production_fits': 0,
             'all_five_methods_model_replacement': True, 'median_and_fedavg_all_three_attacks': True,
             'training_subset_and_source_labels_unchanged': True, 'same_initial_weights_per_architecture': True,
             'bound_policy': 'match_malicious_count', 'known_bound_in_results_and_history_verified': True,
             'paired_rows_verified': len(paired), 'subprocess_reuse_verified': True,
             'attack_scale_identity_guard_verified': True, 'figures_written': 3*len(cfg['models'])})
        print(f'SECURITY_SWEEP_GPU_SMOKE_PASSED: {len(completed)} synthetic fits, models={cfg["models"]}, all methods, matched reports, training subset integrity, transmission scaling and reuse.', flush=True)


if __name__ == '__main__':
    main()
