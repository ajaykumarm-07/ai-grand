"""
Shared Utilities for Underwater Acoustic Anomaly Detection System

This module provides common utility functions, data structures, and helper
classes used across the entire acoustic detection system.
"""

import numpy as np
import librosa
import json
import yaml
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
from datetime import datetime
import logging
from dataclasses import dataclass, asdict
import pickle
import base64


@dataclass
class AudioConfig:
    """Audio processing configuration"""
    sample_rate: int = 48000
    n_mels: int = 128
    n_fft: int = 2048
    hop_length: int = 512
    win_length: int = 2048
    target_length: int = 94  # For 1-second clips at default hop_length
    normalize: bool = True


@dataclass
class ModelConfig:
    """Model configuration"""
    framework: str = 'tensorflow'  # 'tensorflow' or 'pytorch'
    model_type: str = 'cnn'  # 'cnn', 'transformer', 'hybrid'
    input_shape: Tuple[int, ...] = (128, 94, 1)  # (n_mels, time, channels)
    num_classes: int = 2
    class_names: List[str] = None
    learning_rate: float = 0.001
    
    def __post_init__(self):
        if self.class_names is None:
            self.class_names = ['normal', 'anomaly']


@dataclass
class SystemConfig:
    """System-wide configuration"""
    target_latency_ms: int = 100
    confidence_threshold: float = 0.7
    alert_threshold: float = 0.8
    alert_cooldown_seconds: float = 5.0
    max_queue_size: int = 100
    enable_monitoring: bool = True
    log_level: str = 'INFO'


class ConfigManager:
    """Configuration management utilities"""
    
    @staticmethod
    def load_config(config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML or JSON file"""
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
                return yaml.safe_load(f)
            elif config_path.suffix.lower() == '.json':
                return json.load(f)
            else:
                raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")
    
    @staticmethod
    def save_config(config: Dict[str, Any], config_path: str):
        """Save configuration to file"""
        config_path = Path(config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w') as f:
            if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
                yaml.dump(config, f, default_flow_style=False, indent=2)
            elif config_path.suffix.lower() == '.json':
                json.dump(config, f, indent=2, default=str)
            else:
                raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")
    
    @staticmethod
    def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
        """Merge two configuration dictionaries"""
        merged = base_config.copy()
        
        for key, value in override_config.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key] = ConfigManager.merge_configs(merged[key], value)
            else:
                merged[key] = value
        
        return merged
    
    @staticmethod
    def create_default_config() -> Dict[str, Any]:
        """Create default system configuration"""
        return {
            'audio': asdict(AudioConfig()),
            'model': asdict(ModelConfig()),
            'system': asdict(SystemConfig()),
            'data_pipeline': {
                'sample_rate': 48000,
                'chunk_duration': 1.0,
                'raw_queue_size': 100,
                'processed_queue_size': 50,
                'use_simulation': True,
                'anomaly_probability': 0.2
            },
            'inference': {
                'target_latency_ms': 100,
                'confidence_threshold': 0.7,
                'batch_size': 1,
                'input_queue_size': 50,
                'output_queue_size': 100
            },
            'alerts': {
                'alert_threshold': 0.8,
                'alert_cooldown_seconds': 5.0
            },
            'monitoring': {
                'target_latency_ms': 100,
                'track_system_resources': True,
                'monitor_interval_seconds': 1.0,
                'max_metrics_history': 10000,
                'max_alerts_history': 1000
            },
            'logging': {
                'log_level': 'INFO',
                'log_file': 'logs/acoustic_system.log',
                'max_log_files': 5,
                'max_log_size_mb': 10
            }
        }


class AudioUtils:
    """Audio processing utilities"""
    
    @staticmethod
    def load_audio(file_path: str, sample_rate: int = 48000) -> Tuple[np.ndarray, int]:
        """Load audio file"""
        try:
            audio, sr = librosa.load(file_path, sr=sample_rate)
            return audio, sr
        except Exception as e:
            logging.error(f"Error loading audio file {file_path}: {e}")
            raise
    
    @staticmethod
    def save_audio(audio: np.ndarray, file_path: str, sample_rate: int = 48000):
        """Save audio to file"""
        try:
            import soundfile as sf
            sf.write(file_path, audio, sample_rate)
        except ImportError:
            # Fallback to librosa
            librosa.output.write_wav(file_path, audio, sample_rate)
    
    @staticmethod
    def extract_mel_spectrogram(audio: np.ndarray, config: AudioConfig) -> np.ndarray:
        """Extract mel spectrogram from audio"""
        try:
            # Ensure audio is 1D
            if len(audio.shape) > 1:
                audio = audio.flatten()
            
            # Normalize audio
            if np.max(np.abs(audio)) > 0:
                audio = audio / np.max(np.abs(audio))
            
            # Extract mel spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=config.sample_rate,
                n_mels=config.n_mels,
                n_fft=config.n_fft,
                hop_length=config.hop_length,
                win_length=config.win_length
            )
            
            # Convert to dB scale
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Ensure consistent length
            if mel_spec_db.shape[1] < config.target_length:
                # Pad with zeros
                pad_width = config.target_length - mel_spec_db.shape[1]
                mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), mode='constant')
            elif mel_spec_db.shape[1] > config.target_length:
                # Truncate
                mel_spec_db = mel_spec_db[:, :config.target_length]
            
            return mel_spec_db
            
        except Exception as e:
            logging.error(f"Error extracting mel spectrogram: {e}")
            raise
    
    @staticmethod
    def generate_synthetic_audio(duration: float, sample_rate: int = 48000, 
                                audio_type: str = 'normal') -> np.ndarray:
        """Generate synthetic audio for testing"""
        num_samples = int(duration * sample_rate)
        t = np.linspace(0, duration, num_samples)
        
        if audio_type == 'normal':
            # Ambient ocean noise (pink noise)
            white_noise = np.random.randn(num_samples)
            freqs = np.fft.fftfreq(num_samples, 1/sample_rate)
            freqs[0] = 1  # Avoid division by zero
            pink_filter = 1.0 / np.sqrt(np.abs(freqs))
            pink_filter[0] = 0
            
            white_fft = np.fft.fft(white_noise)
            pink_fft = white_fft * pink_filter
            pink_noise = np.real(np.fft.ifft(pink_fft))
            
            return pink_noise * 0.5
            
        elif audio_type == 'drone':
            # Drone signature with amplitude modulation
            carrier_freq = np.random.choice([1200, 1500, 1800])
            mod_freq = 5
            
            # Natural amplitude modulation
            audio = (1 + 0.3 * np.sin(2 * np.pi * mod_freq * t)) * \
                   np.sin(2 * np.pi * carrier_freq * t)
            
            # Add background noise
            background = AudioUtils.generate_synthetic_audio(duration, sample_rate, 'normal') * 0.2
            
            return audio * 0.8 + background
            
        elif audio_type == 'explosion':
            # Explosion signature (decaying broadband noise)
            decay_factor = np.exp(-5 * t)
            noise = np.random.randn(num_samples)
            audio = decay_factor * noise
            
            # Add background noise
            background = AudioUtils.generate_synthetic_audio(duration, sample_rate, 'normal') * 0.2
            
            return audio * 0.8 + background
            
        else:
            raise ValueError(f"Unknown audio type: {audio_type}")
    
    @staticmethod
    def calculate_snr(signal: np.ndarray, noise: np.ndarray) -> float:
        """Calculate Signal-to-Noise Ratio"""
        signal_power = np.mean(signal ** 2)
        noise_power = np.mean(noise ** 2)
        
        if noise_power == 0:
            return float('inf')
        
        snr = 10 * np.log10(signal_power / noise_power)
        return snr
    
    @staticmethod
    def add_noise(audio: np.ndarray, snr_db: float) -> np.ndarray:
        """Add noise to audio signal with specified SNR"""
        signal_power = np.mean(audio ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        
        noise = np.random.randn(len(audio)) * np.sqrt(noise_power)
        
        return audio + noise


class DataUtils:
    """Data processing and validation utilities"""
    
    @staticmethod
    def validate_audio_chunk(audio: np.ndarray, sample_rate: int) -> bool:
        """Validate audio chunk data"""
        if not isinstance(audio, np.ndarray):
            return False
        
        if len(audio.shape) > 2:
            return False
        
        if len(audio) == 0:
            return False
        
        if sample_rate <= 0:
            return False
        
        # Check for NaN or infinite values
        if np.any(np.isnan(audio)) or np.any(np.isinf(audio)):
            return False
        
        return True
    
    @staticmethod
    def normalize_features(features: np.ndarray, 
                          method: str = 'standard') -> np.ndarray:
        """Normalize feature arrays"""
        if method == 'standard':
            # Standard normalization (zero mean, unit variance)
            mean = np.mean(features)
            std = np.std(features)
            return (features - mean) / (std + 1e-8)
        
        elif method == 'minmax':
            # Min-max normalization
            min_val = np.min(features)
            max_val = np.max(features)
            return (features - min_val) / (max_val - min_val + 1e-8)
        
        elif method == 'robust':
            # Robust normalization using percentiles
            q25 = np.percentile(features, 25)
            q75 = np.percentile(features, 75)
            median = np.median(features)
            iqr = q75 - q25
            return (features - median) / (iqr + 1e-8)
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    @staticmethod
    def split_audio_chunks(audio: np.ndarray, chunk_duration: float, 
                          sample_rate: int, overlap: float = 0.0) -> List[np.ndarray]:
        """Split audio into chunks"""
        chunk_samples = int(chunk_duration * sample_rate)
        overlap_samples = int(overlap * sample_rate)
        step_samples = chunk_samples - overlap_samples
        
        chunks = []
        start = 0
        
        while start + chunk_samples <= len(audio):
            chunk = audio[start:start + chunk_samples]
            chunks.append(chunk)
            start += step_samples
        
        return chunks
    
    @staticmethod
    def encode_array(array: np.ndarray) -> str:
        """Encode numpy array to base64 string"""
        return base64.b64encode(pickle.dumps(array)).decode('utf-8')
    
    @staticmethod
    def decode_array(encoded_str: str) -> np.ndarray:
        """Decode base64 string to numpy array"""
        return pickle.loads(base64.b64decode(encoded_str.encode('utf-8')))
    
    @staticmethod
    def calculate_checksum(data: Union[np.ndarray, bytes, str]) -> str:
        """Calculate MD5 checksum of data"""
        if isinstance(data, np.ndarray):
            data = data.tobytes()
        elif isinstance(data, str):
            data = data.encode('utf-8')
        
        return hashlib.md5(data).hexdigest()


class ModelUtils:
    """Model-related utilities"""
    
    @staticmethod
    def count_parameters(model) -> int:
        """Count model parameters"""
        try:
            # TensorFlow/Keras model
            if hasattr(model, 'count_params'):
                return model.count_params()
            
            # PyTorch model
            elif hasattr(model, 'parameters'):
                return sum(p.numel() for p in model.parameters())
            
            else:
                return 0
                
        except Exception:
            return 0
    
    @staticmethod
    def get_model_size_mb(model_path: str) -> float:
        """Get model file size in MB"""
        try:
            size_bytes = Path(model_path).stat().st_size
            return size_bytes / (1024 * 1024)
        except Exception:
            return 0.0
    
    @staticmethod
    def validate_model_input(input_data: np.ndarray, 
                           expected_shape: Tuple[int, ...]) -> bool:
        """Validate model input shape"""
        if not isinstance(input_data, np.ndarray):
            return False
        
        # Check if shapes are compatible (allowing for batch dimension)
        if len(input_data.shape) == len(expected_shape):
            return input_data.shape == expected_shape
        elif len(input_data.shape) == len(expected_shape) + 1:
            return input_data.shape[1:] == expected_shape
        else:
            return False


class TimeUtils:
    """Time-related utilities"""
    
    @staticmethod
    def format_duration(seconds: float) -> str:
        """Format duration in human-readable format"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.1f}m"
        else:
            hours = seconds / 3600
            return f"{hours:.1f}h"
    
    @staticmethod
    def timestamp_to_str(timestamp: datetime, format_str: str = "%Y-%m-%d %H:%M:%S") -> str:
        """Convert timestamp to string"""
        return timestamp.strftime(format_str)
    
    @staticmethod
    def str_to_timestamp(time_str: str, format_str: str = "%Y-%m-%d %H:%M:%S") -> datetime:
        """Convert string to timestamp"""
        return datetime.strptime(time_str, format_str)


class FileUtils:
    """File and directory utilities"""
    
    @staticmethod
    def ensure_directory(directory: str):
        """Ensure directory exists"""
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    @staticmethod
    def get_file_list(directory: str, pattern: str = "*") -> List[str]:
        """Get list of files matching pattern"""
        return [str(p) for p in Path(directory).glob(pattern)]
    
    @staticmethod
    def safe_filename(filename: str) -> str:
        """Create safe filename by removing invalid characters"""
        invalid_chars = '<>:"/\\|?*'
        for char in invalid_chars:
            filename = filename.replace(char, '_')
        return filename
    
    @staticmethod
    def backup_file(filepath: str, backup_suffix: str = ".bak"):
        """Create backup of file"""
        original_path = Path(filepath)
        if original_path.exists():
            backup_path = original_path.with_suffix(original_path.suffix + backup_suffix)
            backup_path.write_bytes(original_path.read_bytes())


# Example usage and testing
def test_utils():
    """Test utility functions"""
    # Test configuration management
    default_config = ConfigManager.create_default_config()
    print("Default config created")
    
    # Test audio utilities
    audio = AudioUtils.generate_synthetic_audio(1.0, 48000, 'drone')
    print(f"Generated synthetic audio: {audio.shape}")
    
    # Test mel spectrogram extraction
    audio_config = AudioConfig()
    mel_spec = AudioUtils.extract_mel_spectrogram(audio, audio_config)
    print(f"Mel spectrogram shape: {mel_spec.shape}")
    
    # Test data validation
    is_valid = DataUtils.validate_audio_chunk(audio, 48000)
    print(f"Audio chunk valid: {is_valid}")
    
    # Test normalization
    normalized = DataUtils.normalize_features(mel_spec, 'standard')
    print(f"Normalized features: mean={np.mean(normalized):.3f}, std={np.std(normalized):.3f}")
    
    # Test time utilities
    duration_str = TimeUtils.format_duration(3661.5)
    print(f"Formatted duration: {duration_str}")
    
    print("All utility tests completed successfully!")


if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Run tests
    test_utils()