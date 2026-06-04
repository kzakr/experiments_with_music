"""
Data pipeline for music classification using spectrograms.
Handles data loading, preprocessing, and preparation for model training.
"""

import os
import cv2
import numpy as np
import pandas as pd
from typing import Tuple, List
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


class SpectrogramDataLoader:
    """Load spectrogram images and create a labeled dataset."""
    
    def __init__(self, image_folder: str, extension: str = ".png"):
        """
        Initialize the data loader.
        
        Args:
            image_folder: Path to folder containing spectrograms organized by chord folders
            extension: File extension to search for (default: ".png")
        """
        self.image_folder = image_folder
        self.extension = extension
        self.df = None
    
    def load_images(self) -> pd.DataFrame:
        """
        Load images from organized folder structure and create DataFrame.
        
        Returns:
            DataFrame with columns: 'chord' (label) and 'image_array' (numpy array)
        """
        data = {"chord": [], "image_array": []}
        
        # Search for all image files in subdirectories
        for root, dirs, files in os.walk(self.image_folder):
            for file in files:
                if file.endswith(self.extension):
                    filepath = os.path.join(root, file)
                    chord_label = os.path.basename(root)
                    
                    # Read image in grayscale
                    img_array = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
                    if img_array is not None:
                        data["chord"].append(chord_label)
                        data["image_array"].append(img_array)
        
        self.df = pd.DataFrame(data)
        return self.df
    
    def resize_images(self, target_size: Tuple[int, int]) -> pd.DataFrame:
        """
        Resize all images to target size.
        
        Args:
            target_size: Tuple of (width, height)
        
        Returns:
            DataFrame with resized images
        """
        if self.df is None:
            raise ValueError("Load images first using load_images()")
        
        self.df["image_array"] = self.df["image_array"].apply(
            lambda img: cv2.resize(img, target_size)
        )
        return self.df


class DataPreprocessor:
    """Preprocess data for model training."""
    
    def __init__(self, df: pd.DataFrame, label_column: str = "chord"):
        """
        Initialize the preprocessor.
        
        Args:
            df: DataFrame with data
            label_column: Name of the column containing labels
        """
        self.df = df.copy()
        self.label_column = label_column
        self.label_encoder = None
        self.unique_classes = None
    
    def encode_labels(self) -> pd.DataFrame:
        """
        Encode categorical labels to integers.
        
        Returns:
            DataFrame with encoded labels in 'label' column
        """
        self.label_encoder = LabelEncoder()
        self.df["label"] = self.label_encoder.fit_transform(self.df[self.label_column])
        self.unique_classes = len(self.label_encoder.classes_)
        return self.df
    
    def get_class_names(self) -> List[str]:
        """Get ordered class names after encoding."""
        if self.label_encoder is None:
            raise ValueError("Encode labels first using encode_labels()")
        return list(self.label_encoder.classes_)
    
    def get_num_classes(self) -> int:
        """Get number of unique classes."""
        if self.unique_classes is None:
            raise ValueError("Encode labels first using encode_labels()")
        return self.unique_classes


class DataSplitter:
    """Split data into training and testing sets."""
    
    def __init__(self, df: pd.DataFrame, feature_column: str = "image_array", 
                 label_column: str = "label", test_size: float = 0.33, 
                 random_state: int = 42):
        """
        Initialize the splitter.
        
        Args:
            df: DataFrame with data
            feature_column: Name of column containing features (images)
            label_column: Name of column containing labels
            test_size: Proportion of data to use for testing
            random_state: Random seed for reproducibility
        """
        self.df = df
        self.feature_column = feature_column
        self.label_column = label_column
        self.test_size = test_size
        self.random_state = random_state
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
    
    def split(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train and test sets.
        
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.df[self.feature_column],
            self.df[self.label_column],
            test_size=self.test_size,
            random_state=self.random_state
        )
        return self.X_train, self.X_test, self.y_train, self.y_test


class DataShaper:
    """Reshape image data for neural network input."""
    
    @staticmethod
    def reshape_images(data, target_shape: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Reshape image arrays to target shape.
        
        Args:
            data: Iterable of image arrays
            target_shape: Target shape (batch_size, height, width, channels)
        
        Returns:
            Reshaped numpy array
        """
        data_list = list(data) if not isinstance(data, list) else data
        return np.array(data_list).reshape(target_shape)
    
    @staticmethod
    def convert_labels_to_categorical(labels, num_classes: int) -> np.ndarray:
        """
        Convert integer labels to one-hot encoded format.
        
        Args:
            labels: Integer labels
            num_classes: Number of classes
        
        Returns:
            One-hot encoded labels
        """
        from tensorflow.keras.utils import to_categorical
        labels_array = np.array(list(labels)) if not isinstance(labels, np.ndarray) else labels
        return to_categorical(labels_array, num_classes)


class DataPipeline:
    """Complete data pipeline orchestrator."""
    
    def __init__(self, image_folder: str, target_size: Tuple[int, int] = (282, 360),
                 test_size: float = 0.33, random_state: int = 42):
        """
        Initialize the complete pipeline.
        
        Args:
            image_folder: Path to folder containing spectrograms
            target_size: Target image size (width, height)
            test_size: Proportion of test data
            random_state: Random seed
        """
        self.image_folder = image_folder
        self.target_size = target_size
        self.test_size = test_size
        self.random_state = random_state
        
        self.loader = None
        self.preprocessor = None
        self.splitter = None
        self.shaper = DataShaper()
        
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.num_classes = None
        self.class_names = None
    
    def execute(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, List[str]]:
        """
        Execute the complete data pipeline.
        
        Returns:
            Tuple of (X_train, X_test, y_train, y_test, num_classes, class_names)
        """
        # Load images
        self.loader = SpectrogramDataLoader(self.image_folder)
        df = self.loader.load_images()
        df = self.loader.resize_images(self.target_size)
        
        # Preprocess data
        self.preprocessor = DataPreprocessor(df)
        df = self.preprocessor.encode_labels()
        
        # Split data
        self.splitter = DataSplitter(df, test_size=self.test_size, 
                                    random_state=self.random_state)
        self.X_train, self.X_test, self.y_train, self.y_test = self.splitter.split()
        
        # Get metadata
        self.num_classes = self.preprocessor.get_num_classes()
        self.class_names = self.preprocessor.get_class_names()
        
        # Reshape data
        batch_train = len(self.X_train)
        batch_test = len(self.X_test)
        height, width = self.target_size[1], self.target_size[0]
        
        self.X_train = self.shaper.reshape_images(
            self.X_train, (batch_train, height, width, 1)
        )
        self.X_test = self.shaper.reshape_images(
            self.X_test, (batch_test, height, width, 1)
        )
        
        # Convert labels to categorical
        self.y_train = self.shaper.convert_labels_to_categorical(
            self.y_train, self.num_classes
        )
        self.y_test = self.shaper.convert_labels_to_categorical(
            self.y_test, self.num_classes
        )
        
        return self.X_train, self.X_test, self.y_train, self.y_test, \
               self.num_classes, self.class_names
