"""
Unit tests for Neural Network model.
"""

import unittest
import numpy as np
import sys
import os

# Add parent directory to path to import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.neural_network import NeuralNetwork
from core.activations import ReLU, Softmax, Linear
from core.losses import MeanSquaredError, CategoricalCrossEntropy


class TestNeuralNetworkClassification(unittest.TestCase):
    """Test cases for Neural Network classification."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        n_samples_per_class = 100
        
        # Create 3 classes in 2D space
        class1 = np.random.randn(n_samples_per_class, 2) + [2, 2]
        class2 = np.random.randn(n_samples_per_class, 2) + [-2, 2]
        class3 = np.random.randn(n_samples_per_class, 2) + [0, -2]
        
        X = np.vstack([class1, class2, class3])
        y = np.hstack([
            np.zeros(n_samples_per_class),
            np.ones(n_samples_per_class),
            np.full(n_samples_per_class, 2)
        ])
        
        # Shuffle data
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]
        
        # Convert to one-hot encoding
        y_onehot = np.zeros((len(y), 3))
        y_onehot[np.arange(len(y)), y.astype(int)] = 1
        
        # Split into train and test
        split_idx = int(0.8 * len(X))
        self.X_train, self.X_test = X[:split_idx], X[split_idx:]
        self.y_train, self.y_test = y_onehot[:split_idx], y_onehot[split_idx:]
    
    def test_neural_network_initialization(self):
        """Test neural network initialization."""
        layers_config = [
            (2, 10, ReLU()),
            (10, 10, ReLU()),
            (10, 3, Softmax())
        ]
        nn = NeuralNetwork(layers_config, loss_function=CategoricalCrossEntropy())
        self.assertEqual(len(nn.layers), 3)
        self.assertIsNotNone(nn.loss_function)
    
    def test_neural_network_forward(self):
        """Test neural network forward pass."""
        layers_config = [
            (2, 10, ReLU()),
            (10, 3, Softmax())
        ]
        nn = NeuralNetwork(layers_config, loss_function=CategoricalCrossEntropy())
        output = nn.forward(self.X_train[:5])
        self.assertEqual(output.shape, (5, 3))
    
    def test_neural_network_training(self):
        """Test neural network training."""
        layers_config = [
            (2, 10, ReLU()),
            (10, 3, Softmax())
        ]
        nn = NeuralNetwork(layers_config, loss_function=CategoricalCrossEntropy())
        
        history = nn.train(
            self.X_train, self.y_train,
            x_val=self.X_test, y_val=self.y_test,
            epochs=20,
            learning_rate=0.01,
            batch_size=32,
            verbose=False
        )
        
        self.assertIn('train_loss', history)
        self.assertIn('val_loss', history)
        self.assertEqual(len(history['train_loss']), 20)
    
    def test_neural_network_evaluation(self):
        """Test neural network evaluation."""
        layers_config = [
            (2, 10, ReLU()),
            (10, 3, Softmax())
        ]
        nn = NeuralNetwork(layers_config, loss_function=CategoricalCrossEntropy())
        nn.train(self.X_train, self.y_train, epochs=20, verbose=False)
        
        accuracy = nn.evaluate_accuracy(self.X_test, self.y_test)
        self.assertGreaterEqual(accuracy, 0.0)
        self.assertLessEqual(accuracy, 1.0)


class TestNeuralNetworkRegression(unittest.TestCase):
    """Test cases for Neural Network regression."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        n_samples = 300
        
        X = np.linspace(-2 * np.pi, 2 * np.pi, n_samples).reshape(-1, 1)
        y = np.sin(X) + 0.1 * np.random.randn(n_samples, 1)
        
        # Split into train and test
        split_idx = int(0.8 * n_samples)
        self.X_train, self.X_test = X[:split_idx], X[split_idx:]
        self.y_train, self.y_test = y[:split_idx], y[split_idx:]
    
    def test_neural_network_regression(self):
        """Test neural network for regression."""
        layers_config = [
            (1, 20, ReLU()),
            (20, 20, ReLU()),
            (20, 1, Linear())
        ]
        nn = NeuralNetwork(layers_config, loss_function=MeanSquaredError())
        
        history = nn.train(
            self.X_train, self.y_train,
            x_val=self.X_test, y_val=self.y_test,
            epochs=50,
            learning_rate=0.001,
            batch_size=32,
            verbose=False
        )
        
        test_loss = nn.evaluate_loss(self.X_test, self.y_test)
        self.assertGreaterEqual(test_loss, 0.0)


if __name__ == '__main__':
    unittest.main()

