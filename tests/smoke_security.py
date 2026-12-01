"""Exercise the training pipeline on small synthetic data, within a temporary run."""
import json
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from shutil import copytree
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, FEATURES, CLASS_NAMES, config, digest_file, dump
import notebook_workflow as workflow
from prepare import prepare
from aggregators import BASELINE, DEFENSES, METHODS, malicious_clients


def main():
    with tempfile.TemporaryDirectory(prefix='security-smoke-', dir=ROOT/'runs') as temporary:
        folder = Path(temporary)
        rng = np.random.default_rng(123)
        raw = pd.DataFrame(rng.uniform(0, 10, (3000, 39)), columns=FEATURES)
        families = np.arange(len(raw)) % 10
        raw['Label'] = (families != 0).astype(int)
        raw['Attack'] = [CLASS_NAMES[i] for i in families]
        raw.to_csv(folder/'source.csv', index=False)
        base = config()
        base.update(source_csv=str(folder/'source.csv'), expected_source_sha256=digest_file(folder/'source.csv'),
                    max_pool_rows=len(raw), chunksize=1000)
        base['partition']['alpha'] = 20.
        dump(folder/'base.json', base)
        c = json.loads((ROOT/'configs/tuning.json').read_text(encoding='utf-8'))
        c.update(base_config=str(folder/'base.json'), run_directory=str(folder/'run'),
                 split_directory=str(folder/'splits'), rounds=2, local_epochs=1,
                 trials_per_model=1, startup_trials=1, experiment_seeds=[42],
                 baseline_epochs=6, profile='baseline', result_directory=str(folder/'run/results'),
                 final_scenarios=['centralized', BASELINE])
        c['security']['attacks'] = ['clean']
        for kind in c['models']:
            anchor = c['model_tuning'][kind]['anchor']
            anchor['batch_size'] = 32
            c['model_tuning'][kind]['search_space'] = {key: [value] for key, value in anchor.items()}
        dump(folder/'config.json', c)
        path = folder/'config.json'
        manifest = prepare(path)
        assert len(manifest['datasets']) == 15
        for kind in c['models']:
            chosen = workflow.tune(kind, path)
            assert chosen['ready_for_final'] and chosen['clip_norm'] > 0
            workflow.run_experiments(kind, path)
        frame = workflow.report(path)
        assert len(frame) == 2*2*16
        for _, values in frame.groupby(['model', 'seed']):
            assert values['scenario'].nunique() == 2
        for kind in c['models']:
            workflow.run_experiments(kind, path, scenarios=[BASELINE])
            paths = (folder/'run/results/binary'/kind).glob('seed_*/*/*/result.json')
            results = [json.loads(p.read_text(encoding='utf-8')) for p in paths]
            assert len({r['initial_weights_sha256'] for r in results}) == 1
        from runtime import tf
        name = next(iter(manifest['datasets']))
        labels = folder/'run/prepared'/name/'fit_y_binary.bin'
        before = digest_file(labels)
        poisoned = workflow.records(folder/'run/prepared', [name], 'binary', 32, poison=True)
        assert all(float(tf.reduce_sum(y)) == 0 for _, y in poisoned)
        assert before == digest_file(labels)
        import aggregation_plots
        files = aggregation_plots.plot(path)
        assert files and all(p.stat().st_size > 0 for p in files)
        comparison = pd.read_csv(folder/'run/results/centralized_vs_fedavg.csv')
        assert len(comparison) == 2*16
        print('SMOKE PASSED: 15 clients, both models, Centralized/FedAvg, reuse and comparison plots.', flush=True)
        robust = deepcopy(c)
        robust.update(profile='robustness', final_scenarios=list(METHODS),
                      result_directory=str(folder/'robust-results'))
        robust['security'].update(attacks=['clean', 'label_flip_attack_to_benign', 'scaled_sign_flip'],
                                  sign_flip_scale=10.)
        robust_path = folder/'robust.json'
        dump(robust_path, robust)
        assert workflow.study_identity(workflow.settings(path)) == workflow.study_identity(workflow.settings(robust_path))
        label_hashes = {n: digest_file(folder/'run/prepared'/n/'fit_y_binary.bin') for n in manifest['datasets']}
        for kind in c['models']:
            source = folder/'run/results/binary'/kind/'seed_42'/BASELINE/'clean'
            target = folder/'robust-results/binary'/kind/'seed_42'/BASELINE/'clean'
            target.parent.mkdir(parents=True, exist_ok=True)
            copytree(source, target)
            workflow.run_experiments(kind, robust_path, attacks=['scaled_sign_flip'])
            expected_bad = malicious_clients(list(manifest['datasets']), 42, 3)
            mask = np.array([n in expected_bad for n in manifest['datasets']])
            for result_path in (folder/'robust-results/binary'/kind).glob('seed_42/*/scaled_sign_flip/result.json'):
                result = json.loads(result_path.read_text(encoding='utf-8'))
                assert result['attack_parameters'] == {'scale': 10.}
                assert result['malicious_clients'] == expected_bad
                history = json.loads((result_path.parent/'history.json').read_text(encoding='utf-8'))
                for record in history:
                    audit = record['aggregation']
                    assert audit['received_updates'] == 15
                    np.testing.assert_allclose(audit['update_norms'],
                        np.array(audit['honest_update_norms'])*np.where(mask, 10., 1.), rtol=1e-12, atol=1e-12)
            clean = json.loads((source/'result.json').read_text(encoding='utf-8'))
            cases = list((folder/'robust-results/binary'/kind).glob('seed_42/*/scaled_sign_flip/result.json'))
            assert len(cases) == 6
            assert all(json.loads(p.read_text(encoding='utf-8'))['initial_weights_sha256'] == clean['initial_weights_sha256']
                       for p in cases)
        assert label_hashes == {n: digest_file(folder/'run/prepared'/n/'fit_y_binary.bin') for n in manifest['datasets']}
        robust_frame = workflow.report(robust_path)
        assert len(robust_frame) == 14*16
        assert set(robust_frame[robust_frame['attack']=='scaled_sign_flip']['attack_scale']) == {10.}
        workflow.run_experiments('dnn', robust_path, attacks=['scaled_sign_flip'])
        different_scale = deepcopy(robust)
        different_scale['security']['sign_flip_scale'] = 20.
        dump(folder/'different-scale.json', different_scale)
        try:
            workflow.report(folder/'different-scale.json')
        except ValueError as error:
            assert 'Stale result' in str(error)
        else:
            raise AssertionError('Results at scale 10 must not be reused at scale 20.')
        assert aggregation_plots.plot(robust_path)
        print('SCALED SIGN-FLIP SMOKE PASSED: both models, all six aggregators, norm x10 only for malicious clients, labels intact, scale identity and reuse.', flush=True)


if __name__ == '__main__':
    main()
