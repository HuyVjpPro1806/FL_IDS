"""TensorFlow client training with explicit, auditable server aggregation."""
import time
import numpy as np
from aggregators import aggregate
from models import make_model, adam


def scaled_sign_flip_scale(settings):
    scale = settings['security'].get('sign_flip_scale', 10.0)
    if (isinstance(scale, bool) or not isinstance(scale, (int, float))
            or not np.isfinite(scale) or scale <= 0):
        raise ValueError('sign_flip_scale must be a finite positive number.')
    return float(scale)


def flatten_weights(weights):
    return np.concatenate([value.reshape(-1) for value in weights]).astype(np.float64)


def restore_weights(flat, template):
    result, cursor = [], 0
    for value in template:
        result.append(flat[cursor:cursor+value.size].reshape(value.shape).astype(value.dtype))
        cursor += value.size
    if cursor != len(flat):
        raise ValueError('Model delta size does not match model weights.')
    return result


def training_step(model, optimizer):
    from runtime import tf
    loss_fn = tf.keras.losses.BinaryCrossentropy()

    @tf.function(input_signature=(tf.TensorSpec([None, 39], tf.float32),
                                 tf.TensorSpec([None, 1], tf.float32)))
    def step(x, y):
        with tf.GradientTape() as tape:
            loss = loss_fn(y, model(x, training=True))
        tf.debugging.assert_all_finite(loss, 'Nonfinite client training loss')
        optimizer.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss
    return step


class FederatedTrainer:
    """Reset local weights and Adam state for every client in every round."""

    def __init__(self, model, settings, kind, params, names, sizes, seed):
        self.model = model
        self.settings = settings
        self.names = names
        self.sizes = sizes
        self.seed = seed
        self.client = make_model(kind, params, 'binary', seed)
        self.optimizer = adam(params['client_learning_rate'], settings)
        self.optimizer.build(self.client.trainable_variables)
        self.initial_optimizer = [value.numpy().copy() for value in self.optimizer.variables()]
        self.step = training_step(self.client, self.optimizer)

    def round(self, datasets, method, malicious, attack, clip_norm=None):
        if attack == 'scaled_sign_flip':
            scale = scaled_sign_flip_scale(self.settings)
            honest_update_norms = []
        weights = self.model.get_weights()
        initial = flatten_weights(weights)
        updates = []
        start = time.monotonic()
        for name, dataset in zip(self.names, datasets):
            self.client.set_weights(weights)
            for variable, value in zip(self.optimizer.variables(), self.initial_optimizer):
                variable.assign(value)
            for x, y in dataset:
                self.step(x, y)
            delta = flatten_weights(self.client.get_weights()) - initial
            if attack == 'sign_flip' and name in malicious:
                delta = -delta
            if attack == 'scaled_sign_flip':
                honest_update_norms.append(float(np.linalg.norm(delta)))
                if name in malicious:
                    delta = -scale * delta
            updates.append(delta)
        client_seconds = time.monotonic() - start
        start = time.monotonic()
        delta, audit = aggregate(updates, self.sizes, method,
                                 self.settings['security']['byzantine_bound'], clip_norm)
        self.model.set_weights(restore_weights(initial + delta, weights))
        audit.update(client_train_seconds=client_seconds,
                     aggregation_seconds=time.monotonic() - start)
        audit['selected_clients'] = [self.names[i] for i in audit['selected_indices']]
        if attack == 'scaled_sign_flip':
            audit.update(attack=attack, attack_parameters={'scale': scale},
                         malicious_clients=list(malicious), honest_update_norms=honest_update_norms)
        return audit
