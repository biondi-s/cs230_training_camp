# Neural Network Library from Scratch

A complete implementation of neural networks from scratch, including perceptrons, multi-layer neural networks, backpropagation, activation functions, and loss functions.

## Features

- **Perceptron**: Single-layer perceptron for binary classification
- **Neural Networks**: Multi-layer feedforward neural networks
- **Backpropagation**: Full implementation of the backpropagation algorithm
- **Activation Functions**: Sigmoid, ReLU, Tanh, Softmax, Linear
- **Loss Functions**: Mean Squared Error, Binary Cross-Entropy, Categorical Cross-Entropy
- **Training Utilities**: Batch training, validation, accuracy evaluation

## Installation

### Option 1: Using Virtual Environment (Recommended)

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Option 2: Global Installation

```bash
pip install -r requirements.txt
```

**Note**: If your IDE shows import errors, make sure to select the Python interpreter from the virtual environment (`venv/bin/python`).

## Project Structure

```
cs230/
├── core/               # Core building blocks
│   ├── activations.py  # Activation functions and their derivatives
│   ├── losses.py       # Loss functions and their gradients
│   └── layer.py        # Neural network layer implementation
├── models/             # Neural network models
│   ├── perceptron.py   # Single-layer perceptron implementation
│   └── neural_network.py  # Multi-layer neural network with backpropagation
├── tests/              # Unit tests
│   ├── test_perceptron.py
│   └── test_neural_network.py
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Quick Start

### Perceptron Example

```python
from models.perceptron import Perceptron
from core.activations import Sigmoid
import numpy as np

# Create data
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 0, 0, 1])

# Create and train perceptron
perceptron = Perceptron(input_size=2, learning_rate=0.1, activation=Sigmoid())
perceptron.train(X, y, epochs=100)

# Make predictions
predictions = perceptron.predict(X)
print(predictions)
```

### Neural Network Example

```python
from models.neural_network import NeuralNetwork
from core.activations import ReLU, Softmax
from core.losses import CategoricalCrossEntropy
import numpy as np

# Create neural network: 2 -> 10 -> 3
layers_config = [
    (2, 10, ReLU()),      # Input: 2 features -> 10 neurons
    (10, 3, Softmax())    # Output: 10 -> 3 classes
]

nn = NeuralNetwork(layers_config, loss_function=CategoricalCrossEntropy())

# Train the network
history = nn.train(
    X_train, y_train,
    x_val=X_val, y_val=y_val,
    epochs=100,
    learning_rate=0.01,
    batch_size=32
)

# Evaluate
accuracy = nn.evaluate_accuracy(X_test, y_test)
print(f"Accuracy: {accuracy:.4f}")
```

## Running Tests

Run the unit tests:

```bash
# Run all tests
python -m pytest tests/

# Or use unittest
python -m unittest discover tests
```

The tests cover:
1. Perceptron initialization, training, and evaluation
2. Neural network for multi-class classification
3. Neural network for regression

## Components

### Activation Functions

- **Sigmoid**: `σ(x) = 1 / (1 + e^(-x))` - Smooth, bounded output
- **ReLU**: `max(0, x)` - Most common activation, helps with vanishing gradients
- **Tanh**: Hyperbolic tangent - Similar to sigmoid but centered at 0
- **Softmax**: Multi-class probability distribution
- **Linear**: Identity function (no activation)

### Loss Functions

- **Mean Squared Error (MSE)**: For regression tasks
- **Binary Cross-Entropy**: For binary classification
- **Categorical Cross-Entropy**: For multi-class classification

### Neural Network Architecture

The `NeuralNetwork` class supports:
- Multiple hidden layers
- Different activation functions per layer
- Batch training with mini-batches
- Validation during training
- Automatic gradient computation via backpropagation

## How It Works

### Forward Pass
1. Input data flows through each layer
2. Each layer computes: `output = activation(input @ weights + bias)`
3. Final output is the network's prediction

### Backward Pass (Backpropagation)
1. Compute loss and its gradient with respect to predictions
2. Propagate gradients backward through each layer
3. Compute gradients for weights and biases
4. Update weights using gradient descent: `weights = weights - learning_rate * gradient`

### Training Loop
1. Forward pass: compute predictions
2. Backward pass: compute gradients
3. Update weights: apply gradient descent
4. Repeat for multiple epochs with mini-batches

## Educational Purpose

This implementation is designed for educational purposes to understand:
- How neural networks work internally
- The mathematics behind backpropagation
- How activation functions affect learning
- How loss functions guide training

## License

This project is provided as-is for educational purposes.

