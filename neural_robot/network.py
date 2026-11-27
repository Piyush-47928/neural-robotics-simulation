"""A tiny feed-forward neural network written with NumPy only."""
import numpy as np


class NeuralNetwork:
    def __init__(self, sizes=(10, 8, 2)):
        self.sizes = tuple(sizes)

    @property
    def n_params(self):
        return sum((i + 1) * o for i, o in zip(self.sizes, self.sizes[1:]))

    def forward(self, inputs, params):
        a, k = np.asarray(inputs, dtype=float), 0
        for i, o in zip(self.sizes, self.sizes[1:]):
            w = params[k:k + i * o].reshape(o, i)
            k += i * o
            b = params[k:k + o]
            k += o
            a = np.tanh(w @ a + b)
        return a
