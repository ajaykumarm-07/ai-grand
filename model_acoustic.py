"""
Acoustic Intrusion Detection Models for Underwater Domain Awareness
Implements CNN and Transformer models for hydrophone/sonar data analysis
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import List, Dict, Tuple, Optional, Union
import librosa
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, f1_score, classification_report
import warnings
warnings.filterwarnings('ignore')


class SpectrogramCNN(nn.Module):
    """
    CNN model for acoustic intrusion detection from spectrograms
    Optimized for underwater acoustic patterns
    """
    
    def __init__(
        self,
        input_shape: Tuple[int, int] = (128, 216),  # (n_mels, time_frames)
        num_classes: int = 5,
        dropout_rate: float = 0.3,
        use_attention: bool = True
    ):
        """
        Initialize CNN model for spectrogram classification
        
        Args:
            input_shape: Input spectrogram shape (frequency, time)
            num_classes: Number of acoustic classes
            dropout_rate: Dropout probability
            use_attention: Whether to use attention mechanism
        """
        super(SpectrogramCNN, self).__init__()
        
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.use_attention = use_attention
        
        # Convolutional layers with batch normalization
        self.conv_layers = nn.Sequential(
            # First block
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout_rate * 0.5),
            
            # Second block
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout_rate * 0.5),
            
            # Third block
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout_rate),
            
            # Fourth block
            nn.Conv2d(128, 256, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        
        # Attention mechanism
        if self.use_attention:
            self.attention = SpatialAttention(256)
        
        # Calculate flattened size
        self.feature_size = 256 * 4 * 4
        
        # Fully connected layers
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_size, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input spectrogram tensor (batch_size, 1, freq, time)
        
        Returns:
            Class logits
        """
        # Convolutional feature extraction
        features = self.conv_layers(x)
        
        # Apply attention if enabled
        if self.use_attention:
            features = self.attention(features)
        
        # Flatten and classify
        features = features.view(features.size(0), -1)
        logits = self.classifier(features)
        
        return logits


class SpatialAttention(nn.Module):
    """Spatial attention mechanism for CNN features"""
    
    def __init__(self, in_channels: int):
        super(SpatialAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 8, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention_weights = self.attention(x)
        return x * attention_weights


class AcousticTransformer(nn.Module):
    """
    Transformer model for acoustic sequence analysis
    Processes spectrogram patches as sequences
    """
    
    def __init__(
        self,
        input_dim: int = 128,  # Frequency dimension
        seq_length: int = 216,  # Time dimension
        num_classes: int = 5,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout_rate: float = 0.1,
        max_seq_length: int = 500
    ):
        """
        Initialize Transformer model for acoustic classification
        
        Args:
            input_dim: Input feature dimension (frequency bins)
            seq_length: Sequence length (time frames)
            num_classes: Number of acoustic classes
            d_model: Model dimension
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            dim_feedforward: Feedforward dimension
            dropout_rate: Dropout probability
            max_seq_length: Maximum sequence length for positional encoding
        """
        super(AcousticTransformer, self).__init__()
        
        self.input_dim = input_dim
        self.seq_length = seq_length
        self.d_model = d_model
        self.num_classes = num_classes
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, dropout_rate, max_seq_length)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout_rate,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, dim_feedforward // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(dim_feedforward // 2, num_classes)
        )
        
        # Learnable class token
        self.class_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input spectrogram (batch_size, time, frequency)
            mask: Optional attention mask
        
        Returns:
            Class logits
        """
        batch_size, seq_len, _ = x.shape
        
        # Project input to model dimension
        x = self.input_projection(x)  # (batch_size, seq_len, d_model)
        
        # Add class token
        class_tokens = self.class_token.expand(batch_size, -1, -1)
        x = torch.cat([class_tokens, x], dim=1)  # (batch_size, seq_len + 1, d_model)
        
        # Add positional encoding
        x = self.positional_encoding(x)
        
        # Apply transformer encoder
        if mask is not None:
            # Extend mask for class token
            cls_mask = torch.zeros(batch_size, 1, device=mask.device, dtype=mask.dtype)
            mask = torch.cat([cls_mask, mask], dim=1)
        
        encoded = self.transformer_encoder(x, src_key_padding_mask=mask)
        
        # Use class token for classification
        cls_output = encoded[:, 0]  # First token is class token
        logits = self.classifier(cls_output)
        
        return logits


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(1), :].transpose(0, 1)
        return self.dropout(x)


class HybridAcousticModel(nn.Module):
    """
    Hybrid model combining CNN and Transformer for acoustic analysis
    Uses CNN for local feature extraction and Transformer for temporal modeling
    """
    
    def __init__(
        self,
        input_shape: Tuple[int, int] = (128, 216),
        num_classes: int = 5,
        cnn_channels: List[int] = [32, 64, 128],
        transformer_layers: int = 4,
        num_heads: int = 8,
        dropout_rate: float = 0.1
    ):
        """
        Initialize hybrid acoustic model
        
        Args:
            input_shape: Input spectrogram shape
            num_classes: Number of classes
            cnn_channels: CNN channel progression
            transformer_layers: Number of transformer layers
            num_heads: Number of attention heads
            dropout_rate: Dropout probability
        """
        super(HybridAcousticModel, self).__init__()
        
        self.input_shape = input_shape
        self.num_classes = num_classes
        
        # CNN feature extractor
        self.cnn_features = self._build_cnn_features(cnn_channels, dropout_rate)
        
        # Calculate feature dimensions after CNN
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, *input_shape)
            cnn_output = self.cnn_features(dummy_input)
            self.feature_dim = cnn_output.shape[1]
            self.seq_len = cnn_output.shape[-1]
        
        # Temporal transformer
        self.temporal_transformer = AcousticTransformer(
            input_dim=self.feature_dim,
            seq_length=self.seq_len,
            num_classes=num_classes,
            d_model=256,
            num_heads=num_heads,
            num_layers=transformer_layers,
            dropout_rate=dropout_rate
        )
        
        self.adaptive_pool = nn.AdaptiveAvgPool1d(216)  # Standard sequence length
    
    def _build_cnn_features(self, channels: List[int], dropout: float) -> nn.Module:
        """Build CNN feature extraction layers"""
        layers = []
        in_channels = 1
        
        for out_channels in channels:
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                nn.Dropout2d(dropout * 0.5)
            ])
            in_channels = out_channels
        
        # Global pooling across frequency dimension
        layers.append(nn.AdaptiveAvgPool2d((1, None)))
        
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input spectrogram (batch_size, 1, freq, time)
        
        Returns:
            Class logits
        """
        # Extract CNN features
        cnn_features = self.cnn_features(x)  # (batch_size, channels, 1, time)
        cnn_features = cnn_features.squeeze(2)  # (batch_size, channels, time)
        
        # Ensure consistent sequence length
        cnn_features = self.adaptive_pool(cnn_features)  # (batch_size, channels, 216)
        
        # Transpose for transformer: (batch_size, time, channels)
        cnn_features = cnn_features.transpose(1, 2)
        
        # Apply transformer
        logits = self.temporal_transformer(cnn_features)
        
        return logits


class AcousticAnomalyDetector(nn.Module):
    """
    Autoencoder-based anomaly detection for acoustic patterns
    Useful for detecting unknown/novel intrusion patterns
    """
    
    def __init__(
        self,
        input_shape: Tuple[int, int] = (128, 216),
        latent_dim: int = 64,
        reconstruction_loss: str = "mse"
    ):
        """
        Initialize acoustic anomaly detector
        
        Args:
            input_shape: Input spectrogram shape
            latent_dim: Latent space dimension
            reconstruction_loss: Loss function for reconstruction
        """
        super(AcousticAnomalyDetector, self).__init__()
        
        self.input_shape = input_shape
        self.latent_dim = latent_dim
        self.reconstruction_loss = reconstruction_loss
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),  # 64 x 108
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, 2, 1),  # 32 x 54
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1),  # 16 x 27
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1),  # 8 x 13
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, latent_dim)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256 * 4 * 4),
            nn.ReLU(),
            nn.Unflatten(1, (256, 4, 4)),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),  # 8 x 8
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),  # 16 x 16
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),  # 32 x 32
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),  # 64 x 64
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, 2, 1),  # 128 x 128
            nn.Tanh()
        )
        
        # Final adaptation layer to match input shape
        self.output_adapter = nn.AdaptiveAvgPool2d(input_shape)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            x: Input spectrogram
        
        Returns:
            Reconstructed spectrogram and latent representation
        """
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        reconstructed = self.output_adapter(reconstructed)
        
        return reconstructed, latent
    
    def detect_anomalies(
        self,
        x: torch.Tensor,
        threshold: Optional[float] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Detect anomalies based on reconstruction error
        
        Args:
            x: Input spectrograms
            threshold: Anomaly threshold (computed if None)
        
        Returns:
            Reconstruction errors and anomaly predictions
        """
        self.eval()
        with torch.no_grad():
            reconstructed, _ = self.forward(x)
            
            # Calculate reconstruction error
            if self.reconstruction_loss == "mse":
                errors = F.mse_loss(reconstructed, x, reduction='none')
            elif self.reconstruction_loss == "mae":
                errors = F.l1_loss(reconstructed, x, reduction='none')
            else:
                raise ValueError(f"Unsupported loss: {self.reconstruction_loss}")
            
            # Average over spatial dimensions
            errors = errors.mean(dim=(1, 2, 3))
            
            # Determine threshold if not provided
            if threshold is None:
                threshold = errors.mean() + 2 * errors.std()
            
            anomalies = errors > threshold
            
        return errors, anomalies


def create_acoustic_model(
    model_type: str = "cnn",
    input_shape: Tuple[int, int] = (128, 216),
    num_classes: int = 5,
    **kwargs
) -> nn.Module:
    """
    Factory function to create acoustic models
    
    Args:
        model_type: Type of model ("cnn", "transformer", "hybrid", "anomaly")
        input_shape: Input spectrogram shape
        num_classes: Number of classes
        **kwargs: Additional model parameters
    
    Returns:
        Acoustic model instance
    """
    model_type = model_type.lower()
    
    if model_type == "cnn":
        return SpectrogramCNN(
            input_shape=input_shape,
            num_classes=num_classes,
            **kwargs
        )
    elif model_type == "transformer":
        return AcousticTransformer(
            input_dim=input_shape[0],
            seq_length=input_shape[1],
            num_classes=num_classes,
            **kwargs
        )
    elif model_type == "hybrid":
        return HybridAcousticModel(
            input_shape=input_shape,
            num_classes=num_classes,
            **kwargs
        )
    elif model_type == "anomaly":
        return AcousticAnomalyDetector(
            input_shape=input_shape,
            **kwargs
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


class AcousticEvaluator:
    """Evaluation utilities for acoustic models"""
    
    def __init__(self, class_names: List[str]):
        self.class_names = class_names
    
    def evaluate_classification(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_scores: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Evaluate classification performance
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_scores: Prediction scores (for AUC)
        
        Returns:
            Evaluation metrics
        """
        metrics = {}
        
        # F1 score
        metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro')
        metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted')
        
        # AUC (if scores provided)
        if y_scores is not None:
            if len(np.unique(y_true)) == 2:
                # Binary classification
                metrics['auc'] = roc_auc_score(y_true, y_scores[:, 1])
            else:
                # Multi-class classification
                metrics['auc'] = roc_auc_score(y_true, y_scores, multi_class='ovr', average='macro')
        
        # Accuracy
        metrics['accuracy'] = (y_true == y_pred).mean()
        
        # Classification report
        report = classification_report(y_true, y_pred, target_names=self.class_names, output_dict=True)
        metrics['classification_report'] = report
        
        return metrics
    
    def visualize_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None
    ):
        """Visualize confusion matrix"""
        from sklearn.metrics import confusion_matrix
        import seaborn as sns
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names
        )
        plt.title('Acoustic Classification Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


if __name__ == "__main__":
    # Example usage and testing
    print("Testing Acoustic Intrusion Detection Models...")
    
    # Test different model architectures
    models_to_test = ["cnn", "transformer", "hybrid", "anomaly"]
    input_shape = (128, 216)
    num_classes = 5
    
    for model_type in models_to_test:
        print(f"\n{model_type.upper()} Model:")
        try:
            if model_type == "anomaly":
                model = create_acoustic_model(model_type, input_shape)
                print(f"  ✓ {model_type} model created successfully")
                
                # Test forward pass
                test_input = torch.randn(2, 1, *input_shape)
                reconstructed, latent = model(test_input)
                print(f"  ✓ Input: {test_input.shape}, Reconstructed: {reconstructed.shape}, Latent: {latent.shape}")
            else:
                model = create_acoustic_model(model_type, input_shape, num_classes)
                print(f"  ✓ {model_type} model created successfully")
                
                # Test forward pass
                test_input = torch.randn(2, 1, *input_shape)
                if model_type == "transformer":
                    test_input = test_input.squeeze(1).transpose(1, 2)  # (batch, time, freq)
                
                output = model(test_input)
                print(f"  ✓ Input: {test_input.shape}, Output: {output.shape}")
        
        except Exception as e:
            print(f"  ✗ Error with {model_type} model: {e}")
    
    print("\nAcoustic model testing completed!")