"""Experiment 2 training; original Centralized/FedAvg training stays unchanged."""
import time
import numpy as np
from federated_training import FederatedTrainer, flatten_weights, restore_weights, scaled_sign_flip_scale
from security_aggregators import aggregate, bound_for_count, BOUND_POLICY, SERVER_KNOWLEDGE


def replacement_scale(names, sizes, malicious):
    mass = sum(size for name, size in zip(names, sizes) if name in malicious)
    if mass <= 0:
        raise ValueError('Model replacement requires positive malicious fit mass.')
    return float(sum(sizes)/mass)


def poison_delta(delta, attack, is_malicious, scale):
    if not is_malicious:
        return delta
    if attack == 'scaled_sign_flip':
        return -scale*delta
    if attack == 'model_replacement':
        return scale*delta
    return delta


class SecurityTrainer(FederatedTrainer):
    def round(self, datasets, method, malicious, attack, clip_norm=None):
        bound = bound_for_count(self.settings['security'], len(malicious), len(self.names))
        weights = self.model.get_weights()
        initial = flatten_weights(weights)
        scale = (scaled_sign_flip_scale(self.settings) if attack == 'scaled_sign_flip' else
                 replacement_scale(self.names, self.sizes, malicious) if attack == 'model_replacement' else 1.)
        updates, norms = [], []

        def reset_and_train(dataset):
            self.client.set_weights(weights)
            for variable, value in zip(self.optimizer.variables(), self.initial_optimizer):
                variable.assign(value)
            for x, y in dataset:
                self.step(x, y)
            return flatten_weights(self.client.get_weights()) - initial

        start = time.monotonic()
        for name, dataset in zip(self.names, datasets):
            local = reset_and_train(dataset)
            norms.append(float(np.linalg.norm(local)))
            updates.append(poison_delta(local, attack, name in malicious, scale))
        client_seconds = time.monotonic()-start
        start = time.monotonic()
        delta, audit = aggregate(updates, self.sizes, method, bound, clip_norm)
        self.model.set_weights(restore_weights(initial+delta, weights))
        audit.update(client_train_seconds=client_seconds,
                     aggregation_seconds=time.monotonic()-start,
                     local_update_norms_before_transmission=norms,
                     malicious_clients=list(malicious), attack=attack, attack_scale=scale,
                     malicious_count=len(malicious), malicious_fraction=len(malicious)/len(self.names),
                     bound_policy=BOUND_POLICY, server_knowledge=SERVER_KNOWLEDGE,
                     within_assumed_byzantine_bound=len(malicious) <= bound)
        audit['selected_clients'] = [self.names[i] for i in audit['selected_indices']]
        return audit
