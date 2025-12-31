"""
Neural Network Layer Implementation

This module contains the Layer class used to build neural networks.
"""

import numpy as np
from .activations import Activation, Linear


class Layer:
    """
    A single layer in a neural network.
    
    Each layer consists of:
    - Weights matrix (W)
    - Bias vector (b)
    - Activation function
    """
    
    def __init__(self, input_size, output_size, activation=None):
        """
        Initialize a neural network layer.
        
        Args:
            input_size: Number of input neurons
            output_size: Number of output neurons
            activation: Activation function (default: Linear)
        """
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation if activation else Linear()
        
        # Initialize weights using Xavier/Glorot initialization
        # This helps with training stability
        limit = np.sqrt(6.0 / (input_size + output_size))
        self.weights = np.random.uniform(-limit, limit, (input_size, output_size))
        self.bias = np.zeros((1, output_size))
        
        # Store inputs and outputs for backpropagation
        self.last_input = None
        self.last_output = None
        self.last_activation_output = None
    
    def forward(self, x):
        """
        Forward pass through the layer.
        
        Args:
            x: Input data (batch_size, input_size)
            
        Returns:
            Output after activation (batch_size, output_size)
        """
        # Store input for backpropagation
        self.last_input = x
        
        # Linear transformation: z = xW + b
        z = np.dot(x, self.weights) + self.bias
        self.last_output = z
        
        # Apply activation function
        output = self.activation.forward(z)
        self.last_activation_output = output
        
        return output
    
    def backward(self, grad_output):
        """
        Backward pass (backpropagation) through the layer.
        
        Args:
            grad_output: Gradient from the next layer (batch_size, output_size)
            
        Returns:
            Gradient with respect to input (batch_size, input_size)
        """
        # Gradient through activation function
        grad_activation = self.activation.backward(self.last_output, grad_output)
        
        # Gradient with respect to weights
        self.grad_weights = np.dot(self.last_input.T, grad_activation)
        
        # Gradient with respect to bias (sum over batch dimension)
        self.grad_bias = np.sum(grad_activation, axis=0, keepdims=True)
        
        # Gradient with respect to input (for previous layer)
        grad_input = np.dot(grad_activation, self.weights.T)
        
        return grad_input
    
    def update_weights(self, learning_rate):
        """
        Update weights and bias using computed gradients.
        
        Args:
            learning_rate: Learning rate for weight updates
        """
        self.weights -= learning_rate * self.grad_weights
        self.bias -= learning_rate * self.grad_bias

