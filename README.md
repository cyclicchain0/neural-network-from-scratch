# Neural Network from Scratch

A small neural network project built incrementally with Python and NumPy. The
current implementation supports dense layers, common activation functions,
MSE loss, backpropagation, and full-batch stochastic gradient descent.

## Requirements

- Python 3.10 or newer
- Dependencies listed in `requirements.txt` (currently NumPy only)

## Setup from a clone

Run these commands from the repository directory:

```bash
git clone <repository-url>
cd neural-network-from-scratch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Run the example

```bash
python examples/forward_pass.py
```

To run a small training example that learns `y = 2x + 1`:

```bash
python examples/train_regression.py
```

The example uses `numpy.random.default_rng(42)`, so the weights and output are
repeatable with the pinned NumPy dependency. Create another generator with a
chosen seed to reproduce your own model initialization:

```python
import numpy as np
from neural_network import DenseLayer

rng = np.random.default_rng(seed=42)
layer = DenseLayer(3, 5, rng=rng)
```

## Run tests

```bash
python -m unittest discover -s tests -v
```

Tests use Python's built-in `unittest` framework, so no test dependency is
needed.

## Project layout

```text
neural_network.py              Core model, activations, MSE, and SGD training
examples/forward_pass.py       Reproducible forward-pass example
examples/train_regression.py   Reproducible linear regression training example
tests/test_neural_network.py   Unit tests
requirements.txt               Pinned runtime dependencies
```

## What the code does

Each `DenseLayer` stores a weight matrix shaped `(input_features, neurons)`
and a bias vector shaped `(neurons,)`. Given a batch `X`, it computes
`X @ weights + biases` and applies the selected activation. `NeuralNetwork`
passes each batch through its layers in order. Softmax normalizes the last
dimension, so each sample's class probabilities sum to one.

`LossFunction("mse")` calculates mean squared error and its gradient.
`NeuralNetwork.train(...)` performs full-batch training: for each epoch it
computes predictions and loss, backpropagates the loss gradient, and asks the
provided `SGD` optimizer to update weights and biases. The returned loss list
contains the loss measured immediately before each epoch's update.

Each dense layer also keeps the input batch and pre-activation values from its
most recent forward pass. These cached arrays will be used when backpropagation
is added. A later forward pass replaces the previous cache.

`ActivationFunction.derivative(name, pre_activation)` provides derivatives
for ReLU, sigmoid, softmax, and linear. Elementwise activations return an array
matching the input shape. Softmax returns a Jacobian matrix per sample because
each probability depends on all logits in that sample.
