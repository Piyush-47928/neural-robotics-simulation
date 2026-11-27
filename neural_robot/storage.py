import json

import numpy as np

from .network import NeuralNetwork


def save_model(path, network, params):
    with open(path, "w") as f:
        json.dump({"sizes": network.sizes, "params": np.round(params, 6).tolist()}, f)


def load_model(path):
    with open(path) as f:
        data = json.load(f)
    return NeuralNetwork(data["sizes"]), np.array(data["params"])
