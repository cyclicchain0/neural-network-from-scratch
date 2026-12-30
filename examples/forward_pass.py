"""Build a small network and print its predictions."""

import sys
from pathlib import Path

import numpy as np

# Make the repository root importable when this file is run by path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neural_network import DenseLayer, NeuralNetwork


def main() -> None:
    # A seeded generator makes the initialized weights and outputs reproducible.
    rng = np.random.default_rng(seed=42)
    network = NeuralNetwork()
    network.add(DenseLayer(3, 5, "relu", rng=rng))
    network.add(DenseLayer(5, 4, "relu", rng=rng))
    network.add(DenseLayer(4, 2, "softmax", rng=rng))

    inputs = np.array(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
        dtype=float,
    )
    predictions = network.forward_prop(inputs)
    print(predictions)
    print("Shape:", predictions.shape)
    print("Row sums:", predictions.sum(axis=1))


if __name__ == "__main__":
    main()
