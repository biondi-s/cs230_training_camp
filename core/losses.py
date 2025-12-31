"""
Loss Functions Module

This module contains various loss functions and their derivatives
used for training neural networks.
"""

import numpy as np


class Loss:
    """Base class for loss functions."""
    
    def forward(self, predictions, targets):
        """Compute the loss value."""
        raise NotImplementedError
    
    def backward(self, predictions, targets):
        """Compute the gradient of the loss with respect to predictions."""
        raise NotImplementedError


class MeanSquaredError(Loss):
    """Mean Squared Error loss: MSE = (1/n) * Σ(y_pred - y_true)²"""
    
    def forward(self, predictions, targets):
        """Compute MSE loss."""
        return np.mean((predictions - targets) ** 2)
    
    def backward(self, predictions, targets):
        """Compute gradient of MSE loss."""
        batch_size = predictions.shape[0]
        return 2 * (predictions - targets) / batch_size


class BinaryCrossEntropy(Loss):
    """Binary Cross-Entropy loss for binary classification."""
    
    def forward(self, predictions, targets):
        """Compute binary cross-entropy loss."""
        # Clip predictions to avoid log(0)
        epsilon = 1e-15
        predictions = np.clip(predictions, epsilon, 1 - epsilon)
        return -np.mean(targets * np.log(predictions) + 
                       (1 - targets) * np.log(1 - predictions))
    
    def backward(self, predictions, targets):
        """Compute gradient of binary cross-entropy loss."""
        epsilon = 1e-15
        predictions = np.clip(predictions, epsilon, 1 - epsilon)
        batch_size = predictions.shape[0]
        return -(targets / predictions - (1 - targets) / (1 - predictions)) / batch_size


class CategoricalCrossEntropy(Loss):
    """Categorical Cross-Entropy loss for multi-class classification."""
    
    def forward(self, predictions, targets):
        """Compute categorical cross-entropy loss."""
        # Clip predictions to avoid log(0)
        epsilon = 1e-15
        predictions = np.clip(predictions, epsilon, 1 - epsilon)
        return -np.mean(np.sum(targets * np.log(predictions), axis=1))
    
    def backward(self, predictions, targets):
        """Compute gradient of categorical cross-entropy loss."""
        epsilon = 1e-15
        predictions = np.clip(predictions, epsilon, 1 - epsilon)
        batch_size = predictions.shape[0]
        return -targets / (predictions * batch_size)

