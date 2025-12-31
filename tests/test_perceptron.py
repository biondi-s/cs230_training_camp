"""
Unit tests for Perceptron model.
"""

import unittest
import numpy as np
import sys
import os

# Add parent directory to path to import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.perceptron import Perceptron
from core.activations import Sigmoid


class TestPerceptron(unittest.TestCase):
    """Test cases for Perceptron."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.n_samples = 200
        
        # Create two classes
        class1 = np.random.randn(self.n_samples // 2, 2) + [2, 2]
        class2 = np.random.randn(self.n_samples // 2, 2) + [-2, -2]
        
        self.X = np.vstack([class1, class2])
        self.y = np.hstack([np.zeros(self.n_samples // 2), np.ones(self.n_samples // 2)])
        
        # Shuffle data
        indices = np.random.permutation(self.n_samples)
        self.X = self.X[indices]
        self.y = self.y[indices]
        
        # Split into train and test
        split_idx = int(0.8 * self.n_samples)
        self.X_train, self.X_test = self.X[:split_idx], self.X[split_idx:]
        self.y_train, self.y_test = self.y[:split_idx], self.y[split_idx:]
    
    def test_perceptron_initialization(self):
        """Test perceptron initialization."""
        perceptron = Perceptron(input_size=2, learning_rate=0.1, activation=Sigmoid())
        self.assertEqual(perceptron.input_size, 2)
        self.assertEqual(perceptron.learning_rate, 0.1)
        self.assertIsNotNone(perceptron.weights)
        self.assertIsNotNone(perceptron.bias)
    
    def test_perceptron_forward(self):
        """Test perceptron forward pass."""
        perceptron = Perceptron(input_size=2, learning_rate=0.1, activation=Sigmoid())
        output = perceptron.forward(self.X_train[:5])
        self.assertEqual(output.shape, (5,))
    
    def test_perceptron_predict(self):
        """Test perceptron prediction."""
        perceptron = Perceptron(input_size=2, learning_rate=0.1, activation=Sigmoid())
        predictions = perceptron.predict(self.X_test)
        self.assertEqual(predictions.shape, self.y_test.shape)
        self.assertTrue(np.all((predictions == 0) | (predictions == 1)))
    
    def test_perceptron_training(self):
        """Test perceptron training."""
        perceptron = Perceptron(input_size=2, learning_rate=0.1, activation=Sigmoid())
        losses = perceptron.train(self.X_train, self.y_train, epochs=50, verbose=False)
        
        self.assertEqual(len(losses), 50)
        self.assertTrue(all(loss >= 0 for loss in losses))
    
    def test_perceptron_evaluation(self):
        """Test perceptron evaluation."""
        perceptron = Perceptron(input_size=2, learning_rate=0.1, activation=Sigmoid())
        perceptron.train(self.X_train, self.y_train, epochs=50, verbose=False)
        
        accuracy = perceptron.evaluate(self.X_test, self.y_test)
        self.assertGreaterEqual(accuracy, 0.0)
        self.assertLessEqual(accuracy, 1.0)


if __name__ == '__main__':
    unittest.main()

