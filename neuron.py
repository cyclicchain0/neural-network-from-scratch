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

neuron = Neuron(3)
x = np.array([2.0, 3.0, 4.0])

print(neuron.forward_prop(x))