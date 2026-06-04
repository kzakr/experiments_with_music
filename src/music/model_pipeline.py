"""
Model pipeline for building and training music classification neural networks.
"""

import numpy as np
from typing import Tuple, Dict, Any
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, BatchNormalization, Dropout, Flatten, Dense, Activation
)
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt


class CNNBuilder:
    """Build convolutional neural network architectures."""
    
    @staticmethod
    def build_simple_cnn(input_shape: Tuple[int, int, int], 
                         num_classes: int) -> Sequential:
        """
        Build a simple CNN model for image classification.
        
        Args:
            input_shape: Shape of input images (height, width, channels)
            num_classes: Number of output classes
        
        Returns:
            Compiled Keras model
        """
        model = Sequential()
        
        # Block 1
        model.add(Conv2D(8, (3, 3), strides=(1, 1), activation='relu', 
                        input_shape=input_shape))
        model.add(MaxPooling2D((2, 2)))
        model.add(BatchNormalization())
        model.add(Dropout(0.2))
        
        # Block 2
        model.add(Conv2D(16, (3, 3), activation='relu'))
        model.add(MaxPooling2D((2, 2)))
        model.add(BatchNormalization())
        model.add(Dropout(0.2))
        
        # Block 3
        model.add(Conv2D(32, (3, 3), activation='relu'))
        model.add(Conv2D(32, (3, 3), activation='relu'))
        model.add(MaxPooling2D((2, 2)))
        model.add(BatchNormalization())
        model.add(Dropout(0.2))
        
        # Block 4
        model.add(Conv2D(64, (3, 3), activation='relu'))
        model.add(Conv2D(64, (3, 3), activation='relu'))
        model.add(MaxPooling2D((2, 2)))
        model.add(BatchNormalization())
        model.add(Dropout(0.2))


        # Block 5
        model.add(Conv2D(128, (3, 3), activation='relu'))
        model.add(Conv2D(128, (3, 3), activation='relu'))
        model.add(MaxPooling2D((2, 2)))
        model.add(BatchNormalization())
        model.add(Dropout(0.2))
        
        # Block 6
        model.add(Conv2D(128, (3, 3), activation='relu'))
        model.add(MaxPooling2D((2, 2)))
        model.add(BatchNormalization())
        model.add(Dropout(0.2))
        
        # Dense layers
        model.add(Flatten())
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.2))
        model.add(Dense(256, activation='relu'))
        model.add(Dropout(0.2))
        model.add(Dense(num_classes, activation='softmax'))
        
        return model


class ModelTrainer:
    """Train neural network models."""
    
    def __init__(self, model: Sequential, learning_rate: float = 0.001):
        """
        Initialize the trainer.
        
        Args:
            model: Keras model to train
            learning_rate: Learning rate for optimizer
        """
        self.model = model
        self.learning_rate = learning_rate
        self.history = None
    
    def compile(self, loss: str = "categorical_crossentropy", 
                metrics: list = None):
        """
        Compile the model.
        
        Args:
            loss: Loss function
            metrics: List of metrics to track
        """
        if metrics is None:
            metrics = ['accuracy']
        
        optimizer = Adam(learning_rate=self.learning_rate)
        self.model.compile(loss=loss, optimizer=optimizer, metrics=metrics)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              epochs: int = 15, batch_size: int = 32, verbose: int = 1) -> Dict[str, Any]:
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity level
        
        Returns:
            Training history
        """
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            verbose=verbose
        )
        return self.history
    
    def get_model(self) -> Sequential:
        """Get the trained model."""
        return self.model


class ModelEvaluator:
    """Evaluate model performance."""
    
    def __init__(self, model: Sequential, class_names: list = None):
        """
        Initialize the evaluator.
        
        Args:
            model: Trained Keras model
            class_names: List of class names for reporting
        """
        self.model = model
        self.class_names = class_names
        self.predictions = None
        self.y_true = None
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model on test set.
        
        Args:
            X_test: Test features
            y_test: Test labels (one-hot encoded)
        
        Returns:
            Dictionary with loss and metrics
        """
        scores = self.model.evaluate(X_test, y_test, verbose=0)
        metrics_dict = {
            metric: score for metric, score in 
            zip(self.model.metrics_names, scores)
        }
        return metrics_dict
    
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Make predictions on test set.
        
        Args:
            X_test: Test features
        
        Returns:
            Predicted probabilities
        """
        self.predictions = self.model.predict(X_test)
        return self.predictions
    
    def get_class_predictions(self) -> np.ndarray:
        """
        Get predicted class labels from probabilities.
        
        Returns:
            Array of predicted class indices
        """
        if self.predictions is None:
            raise ValueError("Make predictions first using predict()")
        return np.argmax(self.predictions, axis=1)
    
    def classification_report(self, y_test: np.ndarray) -> str:
        """
        Generate classification report.
        
        Args:
            y_test: True labels (one-hot encoded)
        
        Returns:
            Classification report string
        """
        if self.predictions is None:
            raise ValueError("Make predictions first using predict()")
        
        y_pred = self.get_class_predictions()
        y_true = np.argmax(y_test, axis=1)
        
        return classification_report(
            y_true, y_pred, target_names=self.class_names
        )
    
    def confusion_matrix(self, y_test: np.ndarray) -> np.ndarray:
        """
        Generate confusion matrix.
        
        Args:
            y_test: True labels (one-hot encoded)
        
        Returns:
            Confusion matrix
        """
        if self.predictions is None:
            raise ValueError("Make predictions first using predict()")
        
        y_pred = self.get_class_predictions()
        y_true = np.argmax(y_test, axis=1)
        
        return confusion_matrix(y_true, y_pred)
    
    def accuracy(self, y_test: np.ndarray) -> float:
        """
        Calculate accuracy.
        
        Args:
            y_test: True labels (one-hot encoded)
        
        Returns:
            Accuracy score
        """
        if self.predictions is None:
            raise ValueError("Make predictions first using predict()")
        
        y_pred = self.get_class_predictions()
        y_true = np.argmax(y_test, axis=1)
        
        return accuracy_score(y_true, y_pred)


class ModelPipeline:
    """Complete model pipeline orchestrator."""
    
    def __init__(self, input_shape: Tuple[int, int, int], num_classes: int,
                 learning_rate: float = 0.001, class_names: list = None):
        """
        Initialize the model pipeline.
        
        Args:
            input_shape: Shape of input images
            num_classes: Number of output classes
            learning_rate: Learning rate for optimizer
            class_names: List of class names
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.class_names = class_names
        
        self.builder = CNNBuilder()
        self.trainer = None
        self.evaluator = None
        self.model = None
    
    def build_model(self) -> Sequential:
        """Build the CNN model."""
        self.model = self.builder.build_simple_cnn(self.input_shape, self.num_classes)
        self.trainer = ModelTrainer(self.model, self.learning_rate)
        self.evaluator = ModelEvaluator(self.model, self.class_names)
        return self.model
    
    def compile_model(self):
        """Compile the model."""
        if self.trainer is None:
            raise ValueError("Build model first using build_model()")
        self.trainer.compile()
    
    def train_model(self, X_train: np.ndarray, y_train: np.ndarray,
                   epochs: int = 15, batch_size: int = 32) -> Dict[str, Any]:
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            epochs: Number of epochs
            batch_size: Batch size
        
        Returns:
            Training history
        """
        if self.trainer is None:
            raise ValueError("Compile model first using compile_model()")
        return self.trainer.train(X_train, y_train, epochs=epochs, batch_size=batch_size)
    
    def evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate the model.
        
        Args:
            X_test: Test features
            y_test: Test labels
        
        Returns:
            Dictionary with evaluation results
        """
        if self.evaluator is None:
            raise ValueError("Build model first using build_model()")
        
        metrics = self.evaluator.evaluate(X_test, y_test)
        predictions = self.evaluator.predict(X_test)
        report = self.evaluator.classification_report(y_test)
        
        return {
            'metrics': metrics,
            'predictions': predictions,
            'report': report,
            'accuracy': self.evaluator.accuracy(y_test)
        }
    
    def get_model(self) -> Sequential:
        """Get the trained model."""
        if self.model is None:
            raise ValueError("Build model first using build_model()")
        return self.model
