"""Numerical and data-integrity regressions for robust FL, without TensorFlow."""
import sys
from pathlib import Path
import unittest
from copy import deepcopy
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aggregators as aggregation
import notebook_workflow as workflow
from common import config
from prepare import partition_pool, mix64, audit_groups
from metrics import binary_metrics
import federated_training as training
import robustness_workflow as robust_workflow
import security_aggregators as current_aggregation


class SecurityWorkflowTests(unittest.TestCase):
    def test_weighted_delta_is_equivalent_to_model_averaging(self):
        initial = np.array([5., -3.])
        models = np.array([[6., 2.], [8., 1.], [2., -4.]])
        sizes = [1, 3, 2]
        delta, _ = aggregation.aggregate(models-initial, sizes, aggregation.BASELINE)
        np.testing.assert_allclose(initial+delta, np.average(models, weights=sizes, axis=0))

    def test_outliers_and_clipping_preserve_expected_coordinate_results(self):
        values = np.array([[1., 0.], [2., 0.], [3., 0.], [5., 0.], [100., 0.]])
        for method, expected in [('median', 3), ('trimmed_mean', 10/3), ('clipped_fedavg', 3.2)]:
            result, _ = aggregation.aggregate(values, np.ones(5), method, bound=1, clip_norm=5)
            self.assertAlmostEqual(result[0], expected)
            self.assertEqual(result[1], 0.)

    def test_bulyan_three_attackers_requires_fifteen_replies(self):
        with self.assertRaisesRegex(ValueError, '15 updates'):
            aggregation.aggregate(np.zeros((14, 2)), np.ones(14), 'bulyan', bound=3)
        values = np.concatenate([np.zeros((12, 2)), np.ones((3, 2))*100])
        result, info = aggregation.aggregate(values, np.ones(15), 'bulyan', bound=3)
        np.testing.assert_array_equal(result, [0., 0.])
        self.assertEqual(len(info['selected_indices']), 9)
        self.assertEqual(info['retained_per_coordinate'], 3)

    def test_krum_excludes_self_when_updates_are_identical(self):
        values = np.array([[0., 0.], [0., 0.], [0., 0.], [1., 0.], [99., 99.]])
        scores = aggregation.krum_scores(values, 1)
        np.testing.assert_array_equal(scores[:3], [0., 0., 0.])
        result, info = aggregation.aggregate(values, np.ones(5), 'krum', bound=1)
        np.testing.assert_array_equal(result, [0., 0.])
        self.assertEqual(info['selected_indices'], [0])

    def test_adversarial_cohort_is_fixed_and_has_three_clients(self):
        names = config()['clients']
        first = aggregation.malicious_clients(names, 42, 3)
        self.assertEqual(first, aggregation.malicious_clients(names, 42, 3))
        self.assertEqual(len(first), 3)
        self.assertNotEqual(first, aggregation.malicious_clients(names, 43, 3))

    def test_fifteen_client_partition_is_disjoint_and_conserves_rows(self):
        base = config()
        row = np.arange(40000, dtype=np.int64)
        families = (row % 10).astype(np.uint8)
        arrays = {'row_id': row, 'group_hash': mix64(row.astype(np.uint64)), 'family': families,
                  'attack_code': families, 'source_attack_mask': np.left_shift(np.uint64(1), families.astype(np.uint64)),
                  'source_group_rows': np.ones(len(row), dtype=np.uint32),
                  'attack_metadata_ambiguous': np.zeros(len(row), dtype=bool)}
        recipes, partition = partition_pool(arrays, base)
        self.assertEqual(len(recipes), 45)
        self.assertEqual(len(partition['sampled_group_client_shares'][0]), 15)
        self.assertEqual(audit_groups(recipes, require_unique=True)['selected_rows'], len(row))
        again, _ = partition_pool(arrays, base)
        for name in recipes:
            np.testing.assert_array_equal(recipes[name]['row_id'], again[name]['row_id'])

    def test_metrics_allow_single_class_client_without_nan(self):
        result = binary_metrics([1, 1, 1], [.1, .9, .2])
        self.assertIsNone(result['far'])
        self.assertAlmostEqual(result['fnr'], 2/3)
        self.assertEqual(result['mcc'], 0.)
        self.assertIsNone(result['balanced_accuracy'])

    def test_plan_has_one_baseline_and_five_additional_methods(self):
        plan = workflow.budget()
        self.assertEqual(plan['clients'], 15)
        self.assertEqual(plan['baseline'], 'fedavg_weighted')
        self.assertNotIn('additional_methods', plan)
        self.assertEqual(plan['total_tuning_fits'], 20)
        self.assertEqual(plan['final_scenarios'], ['centralized', 'fedavg_weighted'])
        self.assertEqual(plan['experiment_seeds'], [42])
        self.assertEqual(workflow.settings()['security']['attacks'], ['clean'])
        self.assertEqual(plan['final_fits_per_model'], 2)
        self.assertNotIn('tensorflow', sys.modules)

    def test_robustness_profile_shares_tuning_and_has_its_own_results(self):
        baseline = workflow.settings()
        robust = robust_workflow.settings()
        self.assertEqual(robust['run_directory'], baseline['run_directory'])
        self.assertNotEqual(workflow.results_root(baseline), robust_workflow.results_root(robust))
        self.assertEqual(robust['experiment_seeds'], [42])
        self.assertEqual(robust['models'], ['cnn'])
        self.assertEqual(set(robust['final_scenarios']), set(current_aggregation.METHODS))
        self.assertEqual(len(current_aggregation.DEFENSES), 4)
        self.assertEqual(robust['security']['attacks'], ['label_flip_attack_to_benign', 'scaled_sign_flip', 'model_replacement'])
        self.assertEqual(robust['security']['sign_flip_scale'], 1.)
        self.assertEqual(robust_workflow.budget()['final_fits'], 90)
        self.assertEqual(robust_workflow.budget()['clean_fits'], 0)

    def test_scaled_sign_flip_rejects_invalid_strengths(self):
        self.assertEqual(training.scaled_sign_flip_scale({'security': {}}), 10.)
        for value in (0, -1, float('inf'), float('nan'), True, '10'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                training.scaled_sign_flip_scale({'security': {'sign_flip_scale': value}})

    def test_scaled_sign_flip_changes_only_the_three_malicious_transmissions(self):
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
        names = config()['clients']
        malicious = aggregation.malicious_clients(names, 42, 3)
        honest = np.arange(1, 31, dtype=float).reshape(15, 2)/16
        expected = honest.copy()
        mask = np.array([name in malicious for name in names])
        expected[mask] *= -10
        for method in aggregation.METHODS:
            trainer = object.__new__(training.FederatedTrainer)
            trainer.model, trainer.client = Model(), Model()
            trainer.optimizer, trainer.initial_optimizer = Optimizer(), []
            trainer.names, trainer.sizes = names, np.arange(1, 16)
            trainer.settings = {'security': {'byzantine_bound': 3, 'sign_flip_scale': 10.}}
            def step(x, y):
                trainer.client.value += x
            trainer.step = step
            datasets = [[(delta, None)] for delta in honest]
            with self.subTest(method=method), patch.object(training, 'aggregate', wraps=aggregation.aggregate) as server:
                audit = trainer.round(datasets, method, malicious, 'scaled_sign_flip', clip_norm=.5)
                np.testing.assert_array_equal(server.call_args.args[0], expected)
                np.testing.assert_allclose(audit['honest_update_norms'], np.linalg.norm(honest, axis=1))
                np.testing.assert_allclose(audit['update_norms'], np.linalg.norm(expected, axis=1))
                self.assertEqual(audit['attack_parameters'], {'scale': 10.})
                self.assertEqual(audit['malicious_clients'], malicious)
                self.assertEqual(audit['received_updates'], 15)

    def test_attack_strength_changes_only_scaled_sign_flip_fit_identity(self):
        c = workflow.settings()
        c['security']['sign_flip_scale'] = 10.
        other = deepcopy(c)
        other['security']['sign_flip_scale'] = 20.
        self.assertEqual(workflow.study_identity(c), workflow.study_identity(other))
        self.assertEqual(workflow.study_identity(c), workflow.study_identity(workflow.settings()))
        params = c['model_tuning']['dnn']['anchor']
        for attack in ['clean', 'label_flip_attack_to_benign', 'sign_flip']:
            self.assertEqual(workflow.fit_identity(c, 'dnn', params, 'fedavg_weighted', attack, 42, 'test'),
                             workflow.fit_identity(other, 'dnn', params, 'fedavg_weighted', attack, 42, 'test'))
        self.assertNotEqual(workflow.fit_identity(c, 'dnn', params, 'fedavg_weighted', 'scaled_sign_flip', 42, 'test'),
                            workflow.fit_identity(other, 'dnn', params, 'fedavg_weighted', 'scaled_sign_flip', 42, 'test'))


if __name__ == '__main__':
    unittest.main()
