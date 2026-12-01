"""Weighted model replacement, fixed fit subsets and paired reporting."""
import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, dump, digest_file
import notebook_workflow as baseline
import robustness_workflow as workflow
from security_aggregators import aggregate, METHODS, malicious_clients, BOUND_POLICY, SERVER_KNOWLEDGE
import security_training as training
from security_training import replacement_scale, poison_delta
from security_data import prepare_view
from metrics import binary_metrics


class SweepTests(unittest.TestCase):
    def test_known_count_is_used_by_the_server_at_all_six_levels(self):
        class Model:
            def __init__(self):
                self.value = np.array([2., -1.])
            def get_weights(self):
                return [self.value.copy()]
            def set_weights(self, weights):
                self.value = weights[0].copy()
        class Optimizer:
            def variables(self):
                return []

        names = [f'client_{i}' for i in range(15)]
        updates = np.column_stack((np.arange(15, dtype=float)**2, np.zeros(15)))
        expected_trimmed = [63., 59., 167/3, 53., 51., 149/3]
        for count in range(1, 7):
            malicious = malicious_clients(names, 42, count)
            for method in ('trimmed_mean', 'krum'):
                trainer = object.__new__(training.SecurityTrainer)
                trainer.model, trainer.client = Model(), Model()
                trainer.optimizer, trainer.initial_optimizer = Optimizer(), []
                trainer.names, trainer.sizes = names, np.arange(1, 16)
                trainer.settings = {'security': {'bound_policy': BOUND_POLICY}}
                def step(x, y):
                    trainer.client.value += x
                trainer.step = step
                with self.subTest(count=count, method=method), patch.object(
                        training, 'aggregate', wraps=aggregate) as server:
                    audit = trainer.round([[(delta, None)] for delta in updates], method,
                                          malicious, 'label_flip_attack_to_benign')
                    np.testing.assert_array_equal(server.call_args.args[0], updates)
                    self.assertEqual(server.call_args.args[3], count)
                    self.assertEqual(len(server.call_args.args), 5)  # No client identities passed to aggregation.
                    self.assertEqual(server.call_args.kwargs, {})
                    self.assertEqual(audit['byzantine_bound'], count)
                    self.assertEqual(audit['bound_policy'], BOUND_POLICY)
                    self.assertEqual(audit['server_knowledge'], SERVER_KNOWLEDGE)
                    self.assertTrue(audit['within_assumed_byzantine_bound'])
                    self.assertEqual(audit['received_updates'], 15)
                    if method == 'trimmed_mean':
                        self.assertEqual(audit['trim_each_tail'], count)
                        self.assertEqual(audit['retained_per_coordinate'], 15-2*count)
                        np.testing.assert_allclose(trainer.model.value, [2+expected_trimmed[count-1], -1.])
                    else:
                        self.assertEqual(audit['krum_neighbors'], 15-count-2)
                        self.assertEqual(len(audit['selected_clients']), 1)
        for method in ('trimmed_mean', 'krum'):
            with self.assertRaisesRegex(ValueError, 'explicit known'):
                aggregate(updates, np.ones(15), method)

    def test_configuration_rejects_fixed_bound_and_infeasible_known_count(self):
        raw = json.loads((ROOT/'configs/robustness.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as temporary:
            path = Path(temporary)/'config.json'
            for change, message in [({'bound_policy': 'fixed'}, 'match_malicious_count'),
                                    ({'byzantine_bound': 3}, 'without a fixed'),
                                    ({'malicious_client_counts': [1, 7]}, 'n >= 2\\*m\\+3')]:
                changed = deepcopy(raw)
                changed['security'].update(change)
                dump(path, changed)
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                    workflow.settings(path)



    def test_replacement_compensates_verified_sample_mass(self):
        names, sizes = ['a', 'b', 'c'], [1, 2, 7]
        malicious = ['a', 'b']
        scale = replacement_scale(names, sizes, malicious)
        self.assertAlmostEqual(scale, 10/3)
        target_delta = np.array([2., -3.])
        sent = [poison_delta(target_delta, 'model_replacement', True, scale),
                poison_delta(target_delta, 'model_replacement', True, scale), np.zeros(2)]
        combined, _ = aggregate(sent, sizes, 'fedavg_weighted')
        np.testing.assert_allclose(combined, target_delta)
        np.testing.assert_array_equal(poison_delta(target_delta, 'model_replacement', False, scale), target_delta)
        np.testing.assert_array_equal(poison_delta(target_delta, 'scaled_sign_flip', True, 10.), -10*target_delta)

    def test_fixed_subset_is_balanced_fit_only_and_shared_by_every_method(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as temporary:
            folder = Path(temporary)
            source, target = folder/'source', folder/'view'
            clients, original = {}, {}
            for i in range(3):
                name = f'client_{i}'
                (source/name).mkdir(parents=True)
                x = np.arange(20*39, dtype=np.float32).reshape(20, 39)+i*1000
                y = np.arange(20, dtype=np.int32)%2
                x.tofile(source/name/'fit_x.bin')
                y.tofile(source/name/'fit_y_binary.bin')
                np.savez(source/name/'fit_meta.npz', row_id=np.arange(20)+100*i)
                clients[name] = {'fit_rows': len(y)}
                original[name] = digest_file(source/name/'fit_y_binary.bin')
            manifest = {'identity': 'synthetic-source', 'datasets': clients}
            view = prepare_view(source, manifest, target, 12, 42)
            self.assertEqual(sum(v['fit_rows'] for v in view['clients'].values()), 48)
            excluded_labels = []
            for name in clients:
                excluded = np.load(target/'clients'/name/'excluded_indices.npy')
                original_y = np.arange(20, dtype=np.int32)%2
                excluded_labels.extend(original_y[excluded])
                y = np.fromfile(target/'clients'/name/'fit_y_binary.bin', dtype=np.int32)
                np.testing.assert_array_equal(y, np.delete(original_y, excluded))
                self.assertEqual(original[name], digest_file(source/name/'fit_y_binary.bin'))
            self.assertEqual(np.bincount(excluded_labels).tolist(), [6, 6])
            self.assertTrue(view['same_training_subset_for_all_methods'])
            self.assertFalse(list(target.glob('*.npz')))
            self.assertEqual(view, prepare_view(source, manifest, target, 12, 42))
            with self.assertRaises(ValueError):
                prepare_view(source, manifest, target, 14, 42)

    def test_grid_and_identity_protect_conditions_and_baseline(self):
        c = workflow.settings()
        self.assertEqual(len(workflow.cases(c)), 90)
        self.assertEqual(c['models'], ['cnn'])
        self.assertEqual({case['model'] for case in workflow.cases(c)}, {'cnn'})
        with self.assertRaises(ValueError):
            workflow.cases(c, models=['dnn'])
        self.assertNotIn('bulyan', METHODS)
        self.assertNotIn('clean', c['security']['attacks'])
        self.assertEqual(c['experiment_seeds'], [42])
        self.assertEqual(c['security']['malicious_client_counts'], list(range(1, 7)))
        self.assertEqual(c['security']['bound_policy'], BOUND_POLICY)
        self.assertNotIn('byzantine_bound', c['security'])
        plan = workflow.budget()
        self.assertEqual([row['byzantine_bound'] for row in plan['bound_schedule']], list(range(1, 7)))
        self.assertEqual([row['trimmed_mean_retained'] for row in plan['bound_schedule']], [13, 11, 9, 7, 5, 3])
        self.assertEqual([row['krum_neighbors'] for row in plan['bound_schedule']], [12, 11, 10, 9, 8, 7])
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as temporary:
            raw = json.loads((ROOT/'configs/robustness.json').read_text(encoding='utf-8'))
            raw['rounds'] = 100
            path = Path(temporary)/'invalid.json'
            dump(path, raw)
            with self.assertRaisesRegex(ValueError, 'silently override'):
                workflow.settings(path)
        self.assertEqual(baseline.study_identity(baseline.settings()),
                         '6b00b3379d5b9745eaf901ceb97dd4937afe998cf14c08810caa1fb5dde2f7f1')
        names = list(workflow.data_manifest(c)['datasets'])
        self.assertTrue(set(malicious_clients(names, 42, 2)) < set(malicious_clients(names, 42, 3)))
        other = deepcopy(c)
        other['security']['sign_flip_scale'] = 20.
        params = workflow.selected_params(c, 'cnn')['params']
        for attack in c['security']['attacks']:
            one = workflow.fit_identity(c, 'cnn', params, 'median', attack, 42, 1)
            two = workflow.fit_identity(c, 'cnn', params, 'median', attack, 42, 2)
            self.assertNotEqual(one, two)
            changed = workflow.fit_identity(other, 'cnn', params, 'median', attack, 42, 1)
            self.assertEqual(one == changed, attack != 'scaled_sign_flip')

    def test_reporting_pairs_only_the_same_attack_count_and_seed(self):
        import pandas as pd
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as temporary:
            folder = Path(temporary)
            raw = json.loads((ROOT/'configs/robustness.json').read_text(encoding='utf-8'))
            raw['result_directory'] = str(folder/'results')
            dump(folder/'config.json', raw)
            c = workflow.settings(folder/'config.json')
            for method, count, scores in [('fedavg_weighted', 1, [.6, .8]),
                                           ('median', 1, [.1, .9]), ('median', 2, [.1, .9])]:
                case = {'model': 'cnn', 'scenario': method, 'attack': 'scaled_sign_flip', 'seed': 42,
                        'malicious_count': count, 'malicious_fraction': count/15}
                chosen = workflow.selected_params(c, 'cnn')
                metrics = binary_metrics([0, 1], scores)
                result = {**case, 'identity': workflow.fit_identity(c, 'cnn', chosen['params'], method,
                    case['attack'], 42, count, chosen['clip_norm']), 'malicious_fit_fraction': .1,
                    'byzantine_bound': count, 'bound_policy': BOUND_POLICY, 'server_knowledge': SERVER_KNOWLEDGE,
                    'within_assumed_byzantine_bound': True,
                    'trim_each_tail': None, 'retained_per_coordinate': None, 'krum_neighbors': None,
                    'attack_parameters': {'scale': 10.}, 'replacement_scale': None,
                    'train_seconds': 1., 'aggregation_seconds': .1,
                    'completed_steps': 1, 'evaluation': {'datasets': {'client': metrics}, 'pooled': metrics,
                                                        'attack_detection_rates': []}}
                path = workflow.case_path(c, case)
                dump(path/'result.json', result)
                dump(path/'history.json', [{'round': 1, 'train_seconds': 1., 'validation': {'pooled': metrics}}])
            frame = workflow.report(folder/'config.json')
            paired = pd.read_csv(folder/'results/paired_vs_fedavg.csv')
            self.assertEqual(len(paired), 2)
            self.assertEqual(set(paired['malicious_count']), {1})
            self.assertTrue((paired['mcc_minus_fedavg'] == 1.).all())
            summary = pd.read_csv(folder/'results/seed_summary.csv')
            self.assertTrue(summary['mcc_std'].isna().all())
            self.assertEqual(len(frame), 6)
            self.assertTrue(frame['byzantine_bound'].eq(frame['malicious_count']).all())
            self.assertEqual(set(frame['bound_policy']), {BOUND_POLICY})
            self.assertEqual(json.loads((folder/'results/progress.json').read_text())['completed_fits'], 3)


if __name__ == '__main__':
    unittest.main()
