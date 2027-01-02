"""Small, NumPy-based building blocks for a neural network."""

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
    """Loss calculations and gradients used by the training loop."""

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

    def backward(self, predictions: Array, targets: Array) -> Array:
        """Return the gradient of mean squared error with respect to predictions."""
        predictions = np.asarray(predictions, dtype=float)
        targets = np.asarray(targets, dtype=float)
        if predictions.shape != targets.shape:
            raise ValueError(
                "predictions and targets must have the same shape; "
                f"got {predictions.shape} and {targets.shape}"
            )
        if predictions.size == 0:
            raise ValueError("predictions and targets must not be empty")
        return (2.0 / predictions.size) * (predictions - targets)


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
        self.weight_gradients: Array | None = None
        self.bias_gradients: Array | None = None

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

    def backward(self, output_gradient: Array) -> Array:
        """Backpropagate a batch gradient and store parameter gradients.

        ``output_gradient`` is dL/dA for this layer's activated output. The
        returned array is dL/dX for the layer's input batch.
        """
        if self.last_inputs is None or self.last_pre_activation is None:
            raise RuntimeError("forward_prop must run before backward")

        output_gradient = np.asarray(output_gradient, dtype=float)
        expected_shape = self.last_pre_activation.shape
        if output_gradient.shape != expected_shape:
            raise ValueError(
                f"output_gradient must have shape {expected_shape}, "
                f"got {output_gradient.shape}"
            )

        activation_gradient = ActivationFunction.derivative(
            self.activation, self.last_pre_activation
        )
        if self.activation == "softmax":
            pre_activation_gradient = np.einsum(
                "bij,bj->bi", activation_gradient, output_gradient
            )
        else:
            pre_activation_gradient = output_gradient * activation_gradient

        self.weight_gradients = self.last_inputs.T @ pre_activation_gradient
        self.bias_gradients = np.sum(pre_activation_gradient, axis=0)
        return pre_activation_gradient @ self.weights.T


class SGD:
    """Full-batch stochastic gradient descent parameter updates."""

    def __init__(self, learning_rate: float = 0.01) -> None:
        if not np.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("learning_rate must be a finite positive number")
        self.learning_rate = float(learning_rate)

    def step(self, network: NeuralNetwork) -> None:
        """Update all network parameters using gradients from the last pass."""
        if not network.layers:
            raise ValueError("cannot update a network with no layers")

        if any(
            layer.weight_gradients is None or layer.bias_gradients is None
            for layer in network.layers
        ):
            raise RuntimeError("run backward before applying an SGD update")
        for layer in network.layers:
            layer.weights -= self.learning_rate * layer.weight_gradients
            layer.biases -= self.learning_rate * layer.bias_gradients


class NeuralNetwork:
    """A sequential collection of dense layers with forward and backward passes."""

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

    def backward(self, output_gradient: Array) -> Array:
        """Backpropagate a gradient from network output to network input."""
        gradient = np.asarray(output_gradient, dtype=float)
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)
        return gradient

    def train(
        self,
        inputs: Array,
        targets: Array,
        *,
        epochs: int,
        optimizer: SGD,
        loss_function: LossFunction | None = None,
    ) -> list[float]:
        """Train on the full input batch and return loss before each update."""
        if not self.layers:
            raise ValueError("cannot train a network with no layers")
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")

        inputs = np.asarray(inputs, dtype=float)
        targets = np.asarray(targets, dtype=float)
        if inputs.ndim != 2 or inputs.shape[0] == 0:
            raise ValueError("inputs must be a non-empty 2D batch")
        if targets.ndim != 2 or targets.shape[0] != inputs.shape[0]:
            raise ValueError("targets must be 2D and have the same batch size as inputs")

        loss_function = loss_function or LossFunction("mse")
        loss_history: list[float] = []
        for _ in range(epochs):
            predictions = self.forward_prop(inputs)
            loss_history.append(loss_function.forward(predictions, targets))
            output_gradient = loss_function.backward(predictions, targets)
            self.backward(output_gradient)
            optimizer.step(self)
        return loss_history
