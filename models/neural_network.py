"""
Neural Network Implementation

A multi-layer neural network with backpropagation.
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from core.layer import Layer
from core.activations import Sigmoid, ReLU, Tanh, Softmax, Linear
from core.losses import Loss, MeanSquaredError, CategoricalCrossEntropy


class NeuralNetwork:
    """
    Multi-layer neural network with backpropagation.
    
    This class implements a feedforward neural network that can be
    trained using backpropagation algorithm.
    """
    
    def __init__(self, layers_config, loss_function=None):
        """
        Initialize the neural network.
        
        Args:
            layers_config: List of tuples (input_size, output_size, activation)
                          First layer's input_size should match input features
            loss_function: Loss function to use (default: MeanSquaredError)
        """
        self.layers = []
        self.loss_function = loss_function if loss_function else MeanSquaredError()
        
        # Create layers
        for config in layers_config:
            input_size, output_size, activation = config
            layer = Layer(input_size, output_size, activation)
            self.layers.append(layer)
    
    def forward(self, x):
        """
        Forward pass through the entire network.
        
        Args:
            x: Input data (batch_size, input_features)
            
        Returns:
            Network output (batch_size, output_size)
        """
        output = x
        for layer in self.layers:
            output = layer.forward(output)
        return output
    
    def backward(self, predictions, targets):
        """
        Backward pass (backpropagation) through the entire network.
        
        Args:
            predictions: Network predictions (batch_size, output_size)
            targets: Target values (batch_size, output_size)
            
        Returns:
            Loss value
        """
        # Compute loss and initial gradient
        loss = self.loss_function.forward(predictions, targets)
        grad = self.loss_function.backward(predictions, targets)
        
        # Backpropagate through layers (in reverse order)
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        
        return loss
    
    def update_weights(self, learning_rate):
        """
        Update all layer weights using computed gradients.
        
        Args:
            learning_rate: Learning rate for weight updates
        """
        for layer in self.layers:
            layer.update_weights(learning_rate)
    
    def train_step(self, x, y, learning_rate):
        """
        Single training step: forward pass, backward pass, weight update.
        
        Args:
            x: Input data (batch_size, input_features)
            y: Target values (batch_size, output_size)
            learning_rate: Learning rate for weight updates
            
        Returns:
            Loss value
        """
        # Forward pass
        predictions = self.forward(x)
        
        # Backward pass
        loss = self.backward(predictions, y)
        
        # Update weights
        self.update_weights(learning_rate)
        
        return loss
    
    def train(self, x_train, y_train, x_val=None, y_val=None, 
              epochs=100, learning_rate=0.01, batch_size=32, verbose=True):
        """
        Train the neural network.
        
        Args:
            x_train: Training data (n_samples, input_features)
            y_train: Training labels (n_samples, output_size)
            x_val: Validation data (optional)
            y_val: Validation labels (optional)
            epochs: Number of training epochs
            learning_rate: Learning rate for weight updates
            batch_size: Batch size for training
            verbose: Whether to print training progress
            
        Returns:
            Dictionary with training history
        """
        n_samples = x_train.shape[0]
        history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
        
        for epoch in range(epochs):
            epoch_losses = []
            
            # Mini-batch training
            indices = np.random.permutation(n_samples)
            for i in range(0, n_samples, batch_size):
                batch_indices = indices[i:i + batch_size]
                x_batch = x_train[batch_indices]
                y_batch = y_train[batch_indices]
                
                # Training step
                loss = self.train_step(x_batch, y_batch, learning_rate)
                epoch_losses.append(loss)
            
            avg_loss = np.mean(epoch_losses)
            history['train_loss'].append(avg_loss)
            
            # Validation
            if x_val is not None and y_val is not None:
                val_loss = self.evaluate_loss(x_val, y_val)
                history['val_loss'].append(val_loss)
                
                # Compute accuracies
                train_acc = self.evaluate_accuracy(x_train, y_train)
                val_acc = self.evaluate_accuracy(x_val, y_val)
                history['train_acc'].append(train_acc)
                history['val_acc'].append(val_acc)
                
                if verbose:
                    print(f"Epoch {epoch + 1}/{epochs} - "
                          f"Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}, "
                          f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
            else:
                if verbose:
                    print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}")
        
        return history
    
    def predict(self, x):
        """
        Make predictions on input data.
        
        Args:
            x: Input data (batch_size, input_features)
            
        Returns:
            Predictions (batch_size, output_size)
        """
        return self.forward(x)
    
    def evaluate_loss(self, x, y):
        """
        Evaluate loss on data.
        
        Args:
            x: Input data (batch_size, input_features)
            y: Target values (batch_size, output_size)
            
        Returns:
            Average loss value
        """
        predictions = self.forward(x)
        return self.loss_function.forward(predictions, y)
    
    def evaluate_accuracy(self, x, y):
        """
        Evaluate accuracy on data (for classification).
        
        Args:
            x: Input data (batch_size, input_features)
            y: Target labels (batch_size, output_size) - one-hot encoded
            
        Returns:
            Accuracy score
        """
        predictions = self.forward(x)
        
        # Convert predictions to class labels
        pred_labels = np.argmax(predictions, axis=1)
        
        # Convert one-hot targets to class labels
        if y.ndim > 1 and y.shape[1] > 1:
            true_labels = np.argmax(y, axis=1)
        else:
            true_labels = y.flatten()
        
        accuracy = np.mean(pred_labels == true_labels)
        return accuracy

