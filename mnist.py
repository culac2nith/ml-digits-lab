"""Optional CPU-only MNIST baseline. Pass a local Keras mnist.npz or use the Keras cache."""
import argparse
import hashlib
import os
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')

import numpy as np
import tensorflow as tf

from digits import save_csv

SHA256 = '731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'


def load(path):
    if path:
        with path.open('rb') as file:
            if hashlib.file_digest(file, 'sha256').hexdigest() != SHA256:
                raise ValueError('Expected the original Keras mnist.npz')
        with np.load(path, allow_pickle=False) as data:
            x, y, images, truth = (data[k] for k in ('x_train', 'y_train', 'x_test', 'y_test'))
    else:
        (x, y), (images, truth) = tf.keras.datasets.mnist.load_data()

    def pixels(a):
        return a.reshape(-1, 784).astype('float32') / 255

    return pixels(x[5000:]), y[5000:].astype('int32'), pixels(images), truth


def trial(data, batches, rate, steps):
    x, y, test, truth = data
    weights = tf.Variable(tf.zeros((784, 10)))
    bias = tf.Variable(tf.zeros(10))
    opt = tf.keras.optimizers.SGD(learning_rate=rate)

    @tf.function
    def update(images, labels):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(
                labels=tf.one_hot(labels, 10), logits=images @ weights + bias))
        params = [weights, bias]
        opt.apply_gradients(zip(tape.gradient(loss, params), params))

    for idx in batches[:steps]:
        update(tf.constant(x[idx]), tf.constant(y[idx]))
    logits = tf.matmul(test, weights) + bias
    correct = int(np.sum(tf.argmax(logits, axis=1).numpy() == truth))
    loss = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(
        labels=tf.one_hot(truth, 10), logits=logits))
    return dict(learning_rate=rate, steps=steps, n=len(truth), correct=correct,
                accuracy=correct/len(truth), test_loss=round(float(loss), 4))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path)
    data = load(cli.parse_args().data)
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    rng = np.random.default_rng(42)
    # 所有设置从相同的权重和同一份随机批次序列开始。
    batches = np.concatenate([rng.permutation(len(data[0])) for _ in range(4)]).reshape(-1, 100)
    with tf.device('/CPU:0'):
        rows = [trial(data, batches, lr, n) for lr, n in [(.1, 1000), (.01, 1000), (.1, 2000)]]
    print(rows)
    save_csv('mnist.csv', rows)
