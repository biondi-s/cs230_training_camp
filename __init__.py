"""
Neural Network Library

A complete implementation of neural networks from scratch, including:
- Perceptron
- Multi-layer neural networks
- Backpropagation
- Activation functions
- Loss functions
- Training and evaluation utilities
"""

from .models.perceptron import Perceptron
from .models.neural_network import NeuralNetwork
from .core.layer import Layer
from .core.activations import (
    Activation, Sigmoid, ReLU, Tanh, Softmax, Linear
)
from .core.losses import (
    Loss, MeanSquaredError, BinaryCrossEntropy, CategoricalCrossEntropy
)

__all__ = [
    'Perceptron',
    'NeuralNetwork',
    'Layer',
    'Activation',
    'Sigmoid',
    'ReLU',
    'Tanh',
    'Softmax',
    'Linear',
    'Loss',
    'MeanSquaredError',
    'BinaryCrossEntropy',
    'CategoricalCrossEntropy',
]

__version__ = '1.0.0'
