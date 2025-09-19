"""
Model Management for Underwater Acoustic Anomaly Detection

This module handles model building, loading, saving, and optimization
for the binary anomaly detection system (normal vs anomaly).
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import logging
from typing import Dict, Any, Optional, Tuple, Union
import joblib
import json
from datetime import datetime


class TensorFlowAnomalyDetector:
    """TensorFlow-based underwater acoustic anomaly detector"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model = None
        self.input_shape = config.get('input_shape', (128, 94, 1))  # (n_mels, time, channels)
        self.model_type = config.get('model_type', 'cnn')
        
        # Binary classification (normal vs anomaly)
        self.num_classes = 2
        self.class_names = ['normal', 'anomaly']
        
        logging.info(f"TensorFlowAnomalyDetector initialized with {self.model_type} architecture")
    
    def build_cnn_model(self) -> keras.Model:
        """Build CNN model for acoustic anomaly detection"""
        inputs = keras.Input(shape=self.input_shape)
        
        # Convolutional layers
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.GlobalAveragePooling2D()(x)
        
        # Dense layers
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        
        # Output layer for binary classification
        outputs = layers.Dense(self.num_classes, activation='softmax', name='predictions')(x)
        
        model = keras.Model(inputs, outputs, name='underwater_anomaly_detector')
        return model
    
    def build_transformer_model(self) -> keras.Model:
        """Build Transformer model for acoustic anomaly detection"""
        inputs = keras.Input(shape=self.input_shape)
        
        # Reshape for transformer (flatten spatial dimensions)
        x = layers.Reshape((self.input_shape[0], self.input_shape[1]))(inputs)
        
        # Positional encoding
        position_embedding = layers.Embedding(
            input_dim=self.input_shape[1], output_dim=self.input_shape[0]
        )
        positions = tf.range(start=0, limit=self.input_shape[1], delta=1)
        positions = position_embedding(positions)
        x = x + positions
        
        # Transformer blocks
        for _ in range(4):
            # Multi-head attention
            attention_output = layers.MultiHeadAttention(
                num_heads=8, key_dim=self.input_shape[0] // 8
            )(x, x)
            x = layers.Add()([x, attention_output])
            x = layers.LayerNormalization()(x)
            
            # Feed forward
            ff_output = layers.Dense(256, activation='relu')(x)
            ff_output = layers.Dense(self.input_shape[0])(ff_output)
            x = layers.Add()([x, ff_output])
            x = layers.LayerNormalization()(x)
        
        # Global pooling and classification
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        outputs = layers.Dense(self.num_classes, activation='softmax', name='predictions')(x)
        
        model = keras.Model(inputs, outputs, name='transformer_anomaly_detector')
        return model
    
    def build_hybrid_model(self) -> keras.Model:
        """Build hybrid CNN-Transformer model"""
        inputs = keras.Input(shape=self.input_shape)
        
        # CNN feature extraction
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        
        x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        # Reshape for transformer
        batch_size = tf.shape(x)[0]
        height, width, channels = x.shape[1], x.shape[2], x.shape[3]
        x = layers.Reshape((height * width, channels))(x)
        
        # Transformer layers
        for _ in range(2):
            attention_output = layers.MultiHeadAttention(
                num_heads=8, key_dim=channels // 8
            )(x, x)
            x = layers.Add()([x, attention_output])
            x = layers.LayerNormalization()(x)
        
        # Global pooling and classification
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        outputs = layers.Dense(self.num_classes, activation='softmax', name='predictions')(x)
        
        model = keras.Model(inputs, outputs, name='hybrid_anomaly_detector')
        return model
    
    def build_model(self) -> keras.Model:
        """Build model based on configuration"""
        if self.model_type == 'cnn':
            self.model = self.build_cnn_model()
        elif self.model_type == 'transformer':
            self.model = self.build_transformer_model()
        elif self.model_type == 'hybrid':
            self.model = self.build_hybrid_model()
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        # Compile model
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config.get('learning_rate', 0.001)),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        logging.info(f"Built {self.model_type} model with {self.model.count_params()} parameters")
        return self.model
    
    def predict(self, features: np.ndarray) -> Tuple[int, float]:
        """Predict anomaly for input features"""
        if self.model is None:
            raise ValueError("Model not loaded. Call build_model() or load_model() first.")
        
        # Ensure correct input shape
        if len(features.shape) == 3:
            features = np.expand_dims(features, axis=0)  # Add batch dimension
        
        # Make prediction
        predictions = self.model.predict(features, verbose=0)
        
        # Get class and confidence
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        return predicted_class, confidence
    
    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Get prediction probabilities"""
        if self.model is None:
            raise ValueError("Model not loaded.")
        
        if len(features.shape) == 3:
            features = np.expand_dims(features, axis=0)
        
        return self.model.predict(features, verbose=0)
    
    def save_model(self, filepath: str, include_metadata: bool = True):
        """Save model and metadata"""
        if self.model is None:
            raise ValueError("No model to save.")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Save TensorFlow model
        self.model.save(filepath.with_suffix('.h5'))
        
        if include_metadata:
            # Save metadata
            metadata = {
                'model_type': self.model_type,
                'input_shape': self.input_shape,
                'num_classes': self.num_classes,
                'class_names': self.class_names,
                'config': self.config,
                'saved_at': datetime.now().isoformat()
            }
            
            with open(filepath.with_suffix('.json'), 'w') as f:
                json.dump(metadata, f, indent=2)
        
        logging.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load model and metadata"""
        filepath = Path(filepath)
        
        # Load TensorFlow model
        model_path = filepath.with_suffix('.h5')
        if model_path.exists():
            self.model = keras.models.load_model(model_path)
            logging.info(f"Model loaded from {model_path}")
        else:
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load metadata if available
        metadata_path = filepath.with_suffix('.json')
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            self.model_type = metadata.get('model_type', self.model_type)
            self.input_shape = metadata.get('input_shape', self.input_shape)
            self.num_classes = metadata.get('num_classes', self.num_classes)
            self.class_names = metadata.get('class_names', self.class_names)
            
            logging.info(f"Model metadata loaded from {metadata_path}")


class PyTorchAnomalyDetector:
    """PyTorch-based underwater acoustic anomaly detector"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.input_shape = config.get('input_shape', (1, 128, 94))  # (channels, n_mels, time)
        self.model_type = config.get('model_type', 'cnn')
        
        self.num_classes = 2
        self.class_names = ['normal', 'anomaly']
        
        logging.info(f"PyTorchAnomalyDetector initialized on {self.device}")
    
    def build_cnn_model(self) -> nn.Module:
        """Build CNN model in PyTorch"""
        class CNNAnomalyDetector(nn.Module):
            def __init__(self, input_shape, num_classes):
                super().__init__()
                
                # Calculate dimensions after convolutions
                self.features = nn.Sequential(
                    # Block 1
                    nn.Conv2d(input_shape[0], 32, kernel_size=3, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Dropout2d(0.25),
                    
                    # Block 2
                    nn.Conv2d(32, 64, kernel_size=3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Dropout2d(0.25),
                    
                    # Block 3
                    nn.Conv2d(64, 128, kernel_size=3, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Dropout2d(0.25),
                    
                    # Block 4
                    nn.Conv2d(128, 256, kernel_size=3, padding=1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((1, 1))
                )
                
                self.classifier = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(256, 512),
                    nn.ReLU(),
                    nn.Dropout(0.5),
                    nn.Linear(512, 256),
                    nn.ReLU(),
                    nn.Dropout(0.5),
                    nn.Linear(256, num_classes)
                )
            
            def forward(self, x):
                x = self.features(x)
                x = self.classifier(x)
                return x
        
        return CNNAnomalyDetector(self.input_shape, self.num_classes)
    
    def build_model(self) -> nn.Module:
        """Build PyTorch model"""
        if self.model_type == 'cnn':
            self.model = self.build_cnn_model()
        else:
            raise ValueError(f"PyTorch model type {self.model_type} not implemented")
        
        self.model.to(self.device)
        
        logging.info(f"Built PyTorch {self.model_type} model")
        return self.model
    
    def predict(self, features: np.ndarray) -> Tuple[int, float]:
        """Predict anomaly for input features"""
        if self.model is None:
            raise ValueError("Model not loaded.")
        
        self.model.eval()
        
        # Convert to tensor and add batch dimension if needed
        if len(features.shape) == 3:
            features = np.expand_dims(features, axis=0)
        
        # Convert to torch tensor and move to device
        features_tensor = torch.FloatTensor(features).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(features_tensor)
            probabilities = F.softmax(outputs, dim=1)
            
            predicted_class = torch.argmax(probabilities, dim=1).cpu().item()
            confidence = torch.max(probabilities, dim=1)[0].cpu().item()
        
        return predicted_class, confidence
    
    def save_model(self, filepath: str, include_metadata: bool = True):
        """Save PyTorch model"""
        if self.model is None:
            raise ValueError("No model to save.")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model state dict
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_type': self.model_type,
            'input_shape': self.input_shape,
            'num_classes': self.num_classes,
            'class_names': self.class_names
        }, filepath.with_suffix('.pth'))
        
        if include_metadata:
            metadata = {
                'model_type': self.model_type,
                'input_shape': self.input_shape,
                'num_classes': self.num_classes,
                'class_names': self.class_names,
                'config': self.config,
                'saved_at': datetime.now().isoformat(),
                'framework': 'pytorch'
            }
            
            with open(filepath.with_suffix('.json'), 'w') as f:
                json.dump(metadata, f, indent=2)
        
        logging.info(f"PyTorch model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load PyTorch model"""
        filepath = Path(filepath)
        model_path = filepath.with_suffix('.pth')
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Build model
        self.model_type = checkpoint.get('model_type', self.model_type)
        self.input_shape = checkpoint.get('input_shape', self.input_shape)
        self.num_classes = checkpoint.get('num_classes', self.num_classes)
        self.class_names = checkpoint.get('class_names', self.class_names)
        
        self.build_model()
        
        # Load state dict
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        logging.info(f"PyTorch model loaded from {model_path}")


class ModelManager:
    """Unified model manager supporting multiple frameworks"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.framework = config.get('framework', 'tensorflow').lower()
        self.model_detector = None
        
        # Initialize appropriate detector
        if self.framework == 'tensorflow':
            self.model_detector = TensorFlowAnomalyDetector(config)
        elif self.framework == 'pytorch':
            self.model_detector = PyTorchAnomalyDetector(config)
        else:
            raise ValueError(f"Unsupported framework: {self.framework}")
        
        logging.info(f"ModelManager initialized with {self.framework} framework")
    
    def build_model(self):
        """Build model"""
        return self.model_detector.build_model()
    
    def predict(self, features: np.ndarray) -> Dict[str, Any]:
        """Predict with unified interface"""
        predicted_class, confidence = self.model_detector.predict(features)
        
        class_name = self.model_detector.class_names[predicted_class]
        is_anomaly = (predicted_class == 1)  # Anomaly class
        
        return {
            'class_id': predicted_class,
            'class_name': class_name,
            'confidence': confidence,
            'is_anomaly': is_anomaly,
            'timestamp': datetime.now().isoformat()
        }
    
    def save_model(self, filepath: str):
        """Save model"""
        self.model_detector.save_model(filepath)
    
    def load_model(self, filepath: str):
        """Load model"""
        self.model_detector.load_model(filepath)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        return {
            'framework': self.framework,
            'model_type': self.model_detector.model_type,
            'input_shape': self.model_detector.input_shape,
            'num_classes': self.model_detector.num_classes,
            'class_names': self.model_detector.class_names
        }


def create_model_manager(config: Dict[str, Any]) -> ModelManager:
    """Create model manager with configuration"""
    return ModelManager(config)


def load_pretrained_model(model_path: str, config: Optional[Dict[str, Any]] = None) -> ModelManager:
    """Load pretrained model"""
    if config is None:
        config = {
            'framework': 'tensorflow',
            'model_type': 'cnn',
            'input_shape': (128, 94, 1)
        }
    
    manager = ModelManager(config)
    manager.load_model(model_path)
    
    return manager


# Example usage and testing
def test_model_manager():
    """Test model manager functionality"""
    config = {
        'framework': 'tensorflow',
        'model_type': 'cnn',
        'input_shape': (128, 94, 1),
        'learning_rate': 0.001
    }
    
    # Create model manager
    manager = ModelManager(config)
    
    # Build model
    model = manager.build_model()
    print(f"Built model: {manager.get_model_info()}")
    
    # Test prediction with dummy data
    dummy_features = np.random.randn(128, 94, 1)
    prediction = manager.predict(dummy_features)
    print(f"Prediction: {prediction}")
    
    # Save model
    manager.save_model("test_model")
    print("Model saved successfully")
    
    # Load model
    manager.load_model("test_model")
    print("Model loaded successfully")


if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Run test
    test_model_manager()