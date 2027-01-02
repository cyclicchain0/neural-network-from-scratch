"""Train a one-layer network to learn y = 2x + 1."""

import sys
from pathlib import Path

import numpy as np

# Make the repository root importable when this file is run by path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neural_network import DenseLayer, NeuralNetwork, SGD


def main() -> None:
    rng = np.random.default_rng(seed=11)
    network = NeuralNetwork()
    network.add(DenseLayer(1, 1, "linear", rng=rng))

    inputs = np.array([[0.0], [1.0], [2.0], [3.0]])
    targets = 2.0 * inputs + 1.0
    losses = network.train(
        inputs,
        targets,
        epochs=300,
        optimizer=SGD(learning_rate=0.05),
    )

    print(f"Initial loss: {losses[0]:.6f}")
    print(f"Final loss:   {losses[-1]:.6f}")
    print("Predictions:")
    print(network.forward_prop(inputs))


if __name__ == "__main__":
    main()
