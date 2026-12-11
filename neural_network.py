import numpy as np

# One simple neuron
class Neuron:
    # Initialization
    def __init__(self, feature_vector_size):
        self.weights = np.random.randn(feature_vector_size)
        self.bias = 0
    # ReLU Activation function
    def relu(self, x):
        return max(0.0, x)
    # Forward Propagation
    def forward_prop(self, feature_vector):
        z = np.dot(feature_vector, self.weights) + self.bias
        return self.relu(z)

# One simple layer
class Layer:
    # Initialization
    def __init__(self, feature_vector_size, num_neurons):
        self.neurons = [
            Neuron(feature_vector_size)
            for _ in range(num_neurons)
        ]
    def forward_prop(self, feature_vector):
        return np.array(
            [
                neuron.forward_prop(feature_vector)
                for neuron in self.neurons
            ]
        )

class DenseLayer:
    # Initialization
    def __init__(self, feature_vector_size, num_neurons):
        self.weights = np.random.randn(
            feature_vector_size, num_neurons
        )
        self.biases = np.zeros(num_neurons)
    # X is the input matrix where each row contains a feature
    def forward_prop(self, X):    
        # Matrix multiplication concisely does the same thing and lot of optimization possible here
        return X @ self.weights + self.biases 