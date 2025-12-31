"""
Activation Functions Module

This module contains various activation functions and their derivatives
used in neural networks.
"""

import numpy as np


class Activation:
    """Base class for activation functions."""
    
    def forward(self, x):
        """Forward pass of the activation function."""
        raise NotImplementedError
    
    def backward(self, x, grad_output):
        """Backward pass (gradient) of the activation function."""
        raise NotImplementedError


class Sigmoid(Activation):
    """Sigmoid activation function: σ(x) = 1 / (1 + e^(-x))"""
    
    def forward(self, x):
        """Compute sigmoid activation."""
        # Clip values to prevent overflow
        x_clipped = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x_clipped))
    
    def backward(self, x, grad_output):
        """Compute gradient of sigmoid."""
        sigmoid_x = self.forward(x)
        return grad_output * sigmoid_x * (1 - sigmoid_x)


class ReLU(Activation):
    """Rectified Linear Unit: ReLU(x) = max(0, x)"""
    
    def forward(self, x):
        """Compute ReLU activation."""
        return np.maximum(0, x)
    
    def backward(self, x, grad_output):
        """Compute gradient of ReLU."""
        return grad_output * (x > 0).astype(float)


class Tanh(Activation):
    """Hyperbolic tangent activation: tanh(x)"""
    
    def forward(self, x):
        """Compute tanh activation."""
        return np.tanh(x)
    
    def backward(self, x, grad_output):
        """Compute gradient of tanh."""
        tanh_x = self.forward(x)
        return grad_output * (1 - tanh_x ** 2)


class Softmax(Activation):
    """Softmax activation function for multi-class classification."""
    
    def forward(self, x):
        """Compute softmax activation."""
        # Subtract max for numerical stability
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    
    def backward(self, x, grad_output):
        """Compute gradient of softmax."""
        softmax_x = self.forward(x)
        # Softmax gradient is more complex, simplified version
        return grad_output * softmax_x * (1 - softmax_x)


class Linear(Activation):
    """Linear activation (no activation): f(x) = x"""
    
    def forward(self, x):
        """Compute linear activation (identity)."""
        return x
    
    def backward(self, x, grad_output):
        """Compute gradient of linear activation."""
        return grad_output

