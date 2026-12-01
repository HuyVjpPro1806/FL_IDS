"""WSL TensorFlow GPU runtime for sequentially simulated federated clients."""
import os
import sys
import json

if os.name == 'nt':
    raise RuntimeError('Run through start_notebooks.cmd or run.cmd in WSL Ubuntu-22.04.')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')

import tensorflow as tf
for gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)

_report = None


def configure():
    global _report
    if _report is not None:
        return _report
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        raise RuntimeError('TensorFlow GPU required. Check WSL/CUDA environment.')
    with tf.device('/GPU:0'):
        probe = tf.linalg.matmul(tf.ones([8, 8]), tf.ones([8, 8]))
    if 'GPU:0' not in probe.device or float(tf.reduce_sum(probe)) != 512:
        raise RuntimeError('TensorFlow GPU probe failed.')
    _report = {'python': sys.version, 'tensorflow': tf.__version__,
               'gpu': tf.config.experimental.get_device_details(gpus[0]).get('device_name'),
               'tensorflow_gpu_probe': 'passed',
               'federated_execution': 'sequential clients; explicit server delta aggregation'}
    print(json.dumps(_report, indent=2), flush=True)
    return _report
