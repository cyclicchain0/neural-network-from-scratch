"""Tests for the forward-pass building blocks."""

import unittest

import numpy as np

from neural_network import ActivationFunction, DenseLayer, LossFunction, NeuralNetwork, SGD


class ActivationFunctionTests(unittest.TestCase):
    def test_relu_and_sigmoid(self) -> None:
        values = np.array([-1.0, 0.0, 1.0])
        np.testing.assert_allclose(ActivationFunction.relu(values), [0.0, 0.0, 1.0])
        np.testing.assert_allclose(
            ActivationFunction.sigmoid(values),
            [0.2689414214, 0.5, 0.7310585786],
        )

    def test_softmax_normalizes_rows_stably(self) -> None:
        probabilities = ActivationFunction.softmax(
            np.array([[1000.0, 1001.0], [-1000.0, -1000.0]])
        )
        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), [1.0, 1.0])

    def test_elementwise_activation_derivatives(self) -> None:
        values = np.array([[-1.0, 0.0, 1.0]])
        np.testing.assert_array_equal(
            ActivationFunction.derivative("relu", values),
            [[0.0, 0.0, 1.0]],
        )
        expected_sigmoid = ActivationFunction.sigmoid(values) * (
            1.0 - ActivationFunction.sigmoid(values)
        )
        np.testing.assert_allclose(
            ActivationFunction.derivative("sigmoid", values), expected_sigmoid
        )
        np.testing.assert_array_equal(
            ActivationFunction.derivative("linear", values), np.ones_like(values)
        )

    def test_softmax_derivative_is_a_jacobian(self) -> None:
        values = np.array([[0.2, -0.4, 1.1]])
        jacobian = ActivationFunction.derivative("softmax", values)
        self.assertEqual(jacobian.shape, (1, 3, 3))
        probabilities = ActivationFunction.softmax(values)[0]
        expected = np.diag(probabilities) - np.outer(probabilities, probabilities)
        np.testing.assert_allclose(jacobian[0], expected)

    def test_unknown_activation_derivative_raises(self) -> None:
        with self.assertRaises(ValueError):
            ActivationFunction.derivative("tanh", np.array([0.0]))


class DenseLayerTests(unittest.TestCase):
    def test_seeded_initialization_is_reproducible(self) -> None:
        first = DenseLayer(3, 2, rng=np.random.default_rng(42))
        second = DenseLayer(3, 2, rng=np.random.default_rng(42))
        np.testing.assert_array_equal(first.weights, second.weights)

    def test_forward_pass_shape(self) -> None:
        layer = DenseLayer(3, 2, "softmax", rng=np.random.default_rng(42))
        inputs = np.ones((4, 3))
        output = layer.forward_prop(inputs)
        self.assertEqual(output.shape, (4, 2))
        np.testing.assert_allclose(output.sum(axis=1), np.ones(4))
        np.testing.assert_array_equal(layer.last_inputs, inputs)
        self.assertEqual(layer.last_pre_activation.shape, (4, 2))

    def test_forward_pass_replaces_cached_values(self) -> None:
        layer = DenseLayer(2, 3, rng=np.random.default_rng(42))
        first_inputs = np.ones((1, 2))
        second_inputs = np.full((2, 2), 2.0)

        layer.forward_prop(first_inputs)
        layer.forward_prop(second_inputs)

        np.testing.assert_array_equal(layer.last_inputs, second_inputs)
        self.assertEqual(layer.last_pre_activation.shape, (2, 3))

    def test_rejects_wrong_feature_count(self) -> None:
        layer = DenseLayer(3, 2)
        with self.assertRaises(ValueError):
            layer.forward_prop(np.ones((2, 4)))

    def test_backward_requires_forward_pass(self) -> None:
        layer = DenseLayer(2, 1)
        with self.assertRaises(RuntimeError):
            layer.backward(np.ones((1, 1)))


class NetworkAndLossTests(unittest.TestCase):
    def test_network_rejects_incompatible_layers(self) -> None:
        network = NeuralNetwork()
        network.add(DenseLayer(3, 4))
        with self.assertRaises(ValueError):
            network.add(DenseLayer(5, 2))

    def test_mse(self) -> None:
        self.assertAlmostEqual(
            LossFunction("mse").forward(np.array([0.0, 1.0]), np.array([0.0, 0.0])),
            0.5,
        )

    def test_mse_gradient(self) -> None:
        predictions = np.array([[0.2, 0.8], [0.4, 0.6]])
        targets = np.array([[0.0, 1.0], [1.0, 0.0]])
        expected = 2.0 * (predictions - targets) / predictions.size
        np.testing.assert_allclose(
            LossFunction("mse").backward(predictions, targets), expected
        )

    def test_network_gradients_match_finite_differences(self) -> None:
        rng = np.random.default_rng(7)
        first = DenseLayer(2, 3, "sigmoid", rng=rng)
        second = DenseLayer(3, 2, "softmax", rng=rng)
        network = NeuralNetwork()
        network.add(first)
        network.add(second)
        loss = LossFunction("mse")
        inputs = np.array([[0.2, -0.3], [0.7, 0.4]])
        targets = np.array([[1.0, 0.0], [0.0, 1.0]])

        predictions = network.forward_prop(inputs)
        prediction_gradient = loss.backward(predictions, targets)
        input_gradient = network.backward(prediction_gradient)
        first_weight_gradient = first.weight_gradients.copy()
        first_bias_gradient = first.bias_gradients.copy()
        analytic_weight_gradient = second.weight_gradients.copy()
        analytic_bias_gradient = second.bias_gradients.copy()

        def numerical_gradient(array: np.ndarray, objective, epsilon: float = 1e-6):
            result = np.zeros_like(array)
            for index in np.ndindex(array.shape):
                original = array[index]
                array[index] = original + epsilon
                plus = objective()
                array[index] = original - epsilon
                minus = objective()
                array[index] = original
                result[index] = (plus - minus) / (2.0 * epsilon)
            return result

        def objective() -> float:
            return loss.forward(network.forward_prop(inputs), targets)

        numerical_first_weights = numerical_gradient(first.weights, objective)
        numerical_first_biases = numerical_gradient(first.biases, objective)
        numerical_weights = numerical_gradient(second.weights, objective)
        numerical_biases = numerical_gradient(second.biases, objective)
        numerical_inputs = numerical_gradient(inputs, objective)

        np.testing.assert_allclose(first_weight_gradient, numerical_first_weights, atol=1e-6)
        np.testing.assert_allclose(first_bias_gradient, numerical_first_biases, atol=1e-6)
        np.testing.assert_allclose(analytic_weight_gradient, numerical_weights, atol=1e-6)
        np.testing.assert_allclose(analytic_bias_gradient, numerical_biases, atol=1e-6)
        np.testing.assert_allclose(input_gradient, numerical_inputs, atol=1e-6)

    def test_mse_rejects_empty_arrays(self) -> None:
        with self.assertRaises(ValueError):
            LossFunction("mse").backward(np.array([]), np.array([]))

    def test_sgd_updates_parameters(self) -> None:
        layer = DenseLayer(1, 1, "linear", rng=np.random.default_rng(3))
        network = NeuralNetwork()
        network.add(layer)
        layer.weight_gradients = np.array([[2.0]])
        layer.bias_gradients = np.array([3.0])
        initial_weights = layer.weights.copy()
        initial_biases = layer.biases.copy()

        SGD(learning_rate=0.1).step(network)

        np.testing.assert_allclose(layer.weights, initial_weights - 0.2)
        np.testing.assert_allclose(layer.biases, initial_biases - 0.3)

    def test_sgd_requires_gradients(self) -> None:
        network = NeuralNetwork()
        network.add(DenseLayer(1, 1, "linear"))
        with self.assertRaises(RuntimeError):
            SGD().step(network)

    def test_train_reduces_linear_regression_loss(self) -> None:
        network = NeuralNetwork()
        network.add(DenseLayer(1, 1, "linear", rng=np.random.default_rng(11)))
        inputs = np.array([[0.0], [1.0], [2.0], [3.0]])
        targets = 2.0 * inputs + 1.0

        losses = network.train(
            inputs,
            targets,
            epochs=300,
            optimizer=SGD(learning_rate=0.05),
        )

        self.assertLess(losses[-1], losses[0])
        self.assertLess(LossFunction().forward(network.forward_prop(inputs), targets), 1e-4)

    def test_train_rejects_invalid_epoch_count(self) -> None:
        network = NeuralNetwork()
        network.add(DenseLayer(1, 1, "linear"))
        with self.assertRaises(ValueError):
            network.train(
                np.ones((1, 1)),
                np.ones((1, 1)),
                epochs=0,
                optimizer=SGD(),
            )


if __name__ == "__main__":
    unittest.main()
