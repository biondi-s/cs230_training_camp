"""
Perceptron Implementation

A single-layer perceptron, the simplest form of a neural network.
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from core.activations import Activation, Linear, Sigmoid


class Perceptron:   
    """
    Single-layer Perceptron for binary classification.
    
    The perceptron learns a linear decision boundary using the
    perceptron learning algorithm.
    """
    
    def __init__(self, input_size, learning_rate=0.01, activation=None):
        """
        Initialize the perceptron.
        
        Args:
            input_size: Number of input features
            learning_rate: Learning rate for weight updates
            activation: Activation function (default: Linear for perceptron rule)
        """
        self.input_size = input_size
        self.learning_rate = learning_rate
        self.activation = activation if activation else Linear()
        
        # Initialize weights and bias
        # Weights: small random values
        self.weights = np.random.randn(input_size) * 0.01
        self.bias = np.random.randn() * 0.01
        
    def forward(self, x):
        """
        Forward pass: compute output of the perceptron.
        
        Args:
            x: Input data (batch_size, input_size)
            
        Returns:
            Output after activation
        """
        # Linear combination: z = x * w + b
        z = np.dot(x, self.weights) + self.bias
        # Apply activation
        return self.activation.forward(z)
    
    def predict(self, x):
        """
        Make predictions on input data.
        
        Args:
            x: Input data (batch_size, input_size)
            
        Returns:
            Predictions (binary: 0 or 1)
        """
        output = self.forward(x)
        # For binary classification, threshold at 0.5
        return (output > 0.5).astype(int)
    
    def train_step(self, x, y):
        """
        Single training step using perceptron learning rule.
        
        Args:
            x: Input data (batch_size, input_size)
            y: Target labels (batch_size,)
            
        Returns:
            Loss value
        """
        # Forward pass
        predictions = self.forward(x)
        
        # Compute error
        error = y - predictions
        
        # Update weights and bias (perceptron learning rule)
        self.weights += self.learning_rate * np.dot(x.T, error)
        self.bias += self.learning_rate * np.sum(error)
        
        # Compute loss (MSE)
        loss = np.mean(error ** 2)
        return loss
    
    def train(self, x, y, epochs=100, verbose=True):
        """
        Train the perceptron.
        
        Args:
            x: Training data (batch_size, input_size)
            y: Training labels (batch_size,)
            epochs: Number of training epochs
            verbose: Whether to print training progress
            
        Returns:
            List of loss values per epoch
        """
        losses = []
        
        for epoch in range(epochs):
            loss = self.train_step(x, y)
            losses.append(loss)
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss:.4f}")
        
        return losses
    
    def evaluate(self, x, y):
        """
        Evaluate the perceptron on test data.
        
        Args:
            x: Test data (batch_size, input_size)
            y: Test labels (batch_size,)
            
        Returns:
            Accuracy score
        """
        predictions = self.predict(x)
        accuracy = np.mean(predictions == y)
        return accuracy

