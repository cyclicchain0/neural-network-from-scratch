import numpy as np

class ActivationFunction:
    @staticmethod
    def relu(X):
        return np.maximum(0.0, X)
    @staticmethod
    def sigmoid(X):
        return 1 / (1 + np.exp(-X))
    @staticmethod
    def softmax(X):
        # For numerical stability
        X_shifted = X - np.max(
            X, axis=-1, keepdims=True
        )
        exp_X = np.exp(X_shifted)

        return exp_X / np.sum(
            exp_X, axis=-1, keepdims=True
        )

class DenseLayer:
    # Initialization
    def __init__(self, feature_vector_size, num_neurons, activation="relu"):
        # He initialization
        self.weights = np.random.randn(
            feature_vector_size, num_neurons
        ) * np.sqrt(2.0 / feature_vector_size)
        self.biases = np.zeros(num_neurons)
        self.activation = activation
    # X is the input matrix where each row contains a sample and each column represents a feature
    def forward_prop(self, X):    
        # Matrix multiplication concisely does the same thing and lot of optimization possible here
        Z = X @ self.weights + self.biases 

        if self.activation == "relu":
            return ActivationFunction.relu(Z)
        elif self.activation == "sigmoid":
            return ActivationFunction.sigmoid(Z)
        elif self.activation == "softmax":
            return ActivationFunction.softmax(Z)
        elif self.activation == "linear":
            return Z
        else:
            raise ValueError(
                f"Unknown activation: {self.activation}"
            )

class NeuralNetwork:
    def __init__(self):
        self.layers = []
    def add(self, layer):
        self.layers.append(layer)
    def forward_prop(self, X):
        output = X
        for layer in self.layers:
            output = layer.forward_prop(output)
        return output

# Simple test
np.random.seed(42)

network = NeuralNetwork()

network.add(DenseLayer(3, 5, "relu"))
network.add(DenseLayer(5, 4, "relu"))
network.add(DenseLayer(4, 2, "softmax"))

X = np.array([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
    [7.0, 8.0, 9.0]
])

predictions = network.forward_prop(X)

print(predictions)
print("Shape:", predictions.shape)
print("Row sums:", predictions.sum(axis=1))