"""Tests for the forward-pass building blocks."""

import unittest

import numpy as np

from neural_network import ActivationFunction, DenseLayer, LossFunction, NeuralNetwork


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


if __name__ == "__main__":
    unittest.main()
