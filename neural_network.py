"""Small, NumPy-based building blocks for a neural network.

This module currently implements inference (the forward pass). Backpropagation
and parameter updates can be added as separate responsibilities later.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


Array = np.ndarray


class ActivationFunction:
    """Stateless activation functions for NumPy arrays."""

    @staticmethod
    def relu(values: Array) -> Array:
        return np.maximum(0.0, values)

    @staticmethod
    def sigmoid(values: Array) -> Array:
        # Clipping avoids overflow in exp for very large-magnitude inputs.
        values = np.clip(values, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-values))

    @staticmethod
    def softmax(values: Array) -> Array:
        """Normalize the final axis, using a shift for numerical stability."""
        shifted = values - np.max(values, axis=-1, keepdims=True)
        exp_values = np.exp(shifted)
        return exp_values / np.sum(exp_values, axis=-1, keepdims=True)

    @staticmethod
    def linear(values: Array) -> Array:
        return values

    @staticmethod
    def relu_derivative(pre_activation: Array) -> Array:
        """Elementwise ReLU derivative; define the derivative at zero as 0."""
        return (pre_activation > 0.0).astype(float)

    @staticmethod
    def sigmoid_derivative(pre_activation: Array) -> Array:
        """Elementwise sigmoid derivative computed from its pre-activation."""
        output = ActivationFunction.sigmoid(pre_activation)
        return output * (1.0 - output)

    @staticmethod
    def softmax_derivative(pre_activation: Array) -> Array:
        """Return the softmax Jacobian for each row, shape (batch, n, n)."""
        probabilities = ActivationFunction.softmax(pre_activation)
        diagonal = np.eye(probabilities.shape[-1]) * probabilities[..., :, None]
        outer_product = probabilities[..., :, None] * probabilities[..., None, :]
        return diagonal - outer_product

    @staticmethod
    def linear_derivative(values: Array) -> Array:
        return np.ones_like(values, dtype=float)

    @staticmethod
    def derivative(name: str, pre_activation: Array) -> Array:
        """Return the derivative for an activation given its pre-activation.

        Elementwise activations return the same shape as the input. Softmax
        returns one Jacobian matrix per row because its outputs are coupled.
        """
        derivatives = {
            "relu": ActivationFunction.relu_derivative,
            "sigmoid": ActivationFunction.sigmoid_derivative,
            "softmax": ActivationFunction.softmax_derivative,
            "linear": ActivationFunction.linear_derivative,
        }
        try:
            derivative_function = derivatives[name]
        except KeyError as error:
            raise ValueError(
                f"Unknown activation {name!r}; choose from {', '.join(derivatives)}"
            ) from error
        return derivative_function(np.asarray(pre_activation, dtype=float))


ACTIVATIONS: dict[str, Callable[[Array], Array]] = {
    "relu": ActivationFunction.relu,
    "sigmoid": ActivationFunction.sigmoid,
    "softmax": ActivationFunction.softmax,
    "linear": ActivationFunction.linear,
}


class LossFunction:
    """Loss calculations. A loss is useful for evaluation; training comes later."""

    def __init__(self, loss_type: str = "mse") -> None:
        if loss_type != "mse":
            raise ValueError(f"Unsupported loss function: {loss_type}")
        self.loss_type = loss_type

    def forward(self, predictions: Array, targets: Array) -> float:
        predictions = np.asarray(predictions, dtype=float)
        targets = np.asarray(targets, dtype=float)
        if predictions.shape != targets.shape:
            raise ValueError(
                "predictions and targets must have the same shape; "
                f"got {predictions.shape} and {targets.shape}"
            )
        return float(np.mean((predictions - targets) ** 2))


class DenseLayer:
    """Fully connected layer with weights shaped (inputs, neurons)."""

    def __init__(
        self,
        feature_vector_size: int,
        num_neurons: int,
        activation: str = "relu",
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        if feature_vector_size <= 0 or num_neurons <= 0:
            raise ValueError("feature_vector_size and num_neurons must be positive")
        if activation not in ACTIVATIONS:
            raise ValueError(
                f"Unknown activation {activation!r}; choose from {', '.join(ACTIVATIONS)}"
            )

        rng = rng if rng is not None else np.random.default_rng()
        # He initialization is a reasonable default for ReLU hidden layers.
        self.weights = rng.standard_normal((feature_vector_size, num_neurons)) * np.sqrt(
            2.0 / feature_vector_size
        )
        self.biases = np.zeros(num_neurons, dtype=float)
        self.activation = activation
        self.input_size = feature_vector_size
        self.output_size = num_neurons
        # Populated on every forward pass and consumed by future backprop code.
        self.last_inputs: Array | None = None
        self.last_pre_activation: Array | None = None

    def forward_prop(self, inputs: Array) -> Array:
        inputs = np.asarray(inputs, dtype=float)
        if inputs.ndim != 2:
            raise ValueError(f"inputs must be a 2D batch, got shape {inputs.shape}")
        if inputs.shape[1] != self.input_size:
            raise ValueError(
                f"layer expects {self.input_size} features, got {inputs.shape[1]}"
            )

        pre_activation = inputs @ self.weights + self.biases
        self.last_inputs = inputs
        self.last_pre_activation = pre_activation
        return ACTIVATIONS[self.activation](pre_activation)


class NeuralNetwork:
    """A sequential collection of layers, currently supporting forward passes."""

    def __init__(self) -> None:
        self.layers: list[DenseLayer] = []

    def add(self, layer: DenseLayer) -> None:
        if self.layers and self.layers[-1].output_size != layer.input_size:
            raise ValueError(
                "layer input size must match the previous layer output size "
                f"({layer.input_size} != {self.layers[-1].output_size})"
            )
        self.layers.append(layer)

    def forward_prop(self, inputs: Array) -> Array:
        output = np.asarray(inputs, dtype=float)
        if output.ndim != 2:
            raise ValueError(f"inputs must be a 2D batch, got shape {output.shape}")
        for layer in self.layers:
            output = layer.forward_prop(output)
        return output
