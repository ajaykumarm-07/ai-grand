# Real-time Underwater Acoustic Anomaly Detection System
# Sub-100ms latency real-time processing with modular architecture
# Requirements: tensorflow, librosa, numpy, streamlit, threading, queue

import numpy as np
import librosa
import tensorflow as tf
import threading
import queue
import time
import logging
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional, Callable, Dict, List, Tuple, Any
from pathlib import Path
import json
import soundfile as sf
from abc import ABC, abstractmethod

# Configure logging for performance tracking
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/realtime_system.log'),
        logging.StreamHandler()
    ]
)

# -----------------------------
# Configuration System
# -----------------------------
@dataclass
class SystemConfig:
    """System configuration with optimized parameters for sub-100ms latency"""
    
    # Audio Processing Parameters
    sample_rate: int = 16000
    audio_duration: float = 2.0  # Reduced for faster processing
    n_mels: int = 64
    hop_length: int = 256  # Optimized for speed
    n_fft: int = 1024
    
    # Real-time Processing Parameters
    buffer_size: int = 4096
    chunk_size: int = 1024
    overlap_ratio: float = 0.5
    max_latency_ms: float = 100.0
    
    # Model Parameters
    model_path: str = "checkpoints/tensorflow_acoustic_classifier.h5"
    tflite_model_path: str = "checkpoints/acoustic_edge.tflite"
    onnx_model_path: str = "checkpoints/acoustic_model.onnx"
    
    # Detection Parameters
    anomaly_threshold: float = 0.7
    confidence_threshold: float = 0.8
    
    # Performance Monitoring
    enable_latency_tracking: bool = True
    enable_performance_logging: bool = True
    performance_log_interval: int = 100  # Log every N inferences
    
    # GUI Parameters
    gui_update_interval: float = 0.1  # 100ms GUI updates
    spectrogram_history: int = 50  # Keep last 50 spectrograms
    
    def __post_init__(self):
        """Validate configuration parameters"""
        self.audio_samples = int(self.sample_rate * self.audio_duration)
        self.chunk_samples = int(self.sample_rate * self.chunk_size / 1000)  # Convert ms to samples
        
        # Ensure directories exist
        Path("checkpoints").mkdir(exist_ok=True)
        Path("logs").mkdir(exist_ok=True)
        Path("results").mkdir(exist_ok=True)

# Global configuration instance
config = SystemConfig()

# -----------------------------
# Performance Monitoring System
# -----------------------------
class PerformanceMonitor:
    """Real-time performance monitoring and latency tracking"""
    
    def __init__(self):
        self.logger = logging.getLogger("PerformanceMonitor")
        self.reset_metrics()
        
    def reset_metrics(self):
        """Reset all performance metrics"""
        self.inference_times = []
        self.preprocessing_times = []
        self.total_latencies = []
        self.throughput_counter = 0
        self.start_time = time.time()
        
    def record_inference(self, preprocess_time: float, inference_time: float, total_latency: float):
        """Record performance metrics for an inference"""
        self.preprocessing_times.append(preprocess_time)
        self.inference_times.append(inference_time)
        self.total_latencies.append(total_latency)
        self.throughput_counter += 1
        
        # Log performance periodically
        if config.enable_performance_logging and len(self.inference_times) % config.performance_log_interval == 0:
            self._log_performance_stats()
            
        # Check latency requirements
        if total_latency > config.max_latency_ms:
            self.logger.warning(f"Latency exceeded target: {total_latency:.1f}ms > {config.max_latency_ms}ms")
    
    def _log_performance_stats(self):
        """Log current performance statistics"""
        if not self.inference_times:
            return
            
        avg_inference = np.mean(self.inference_times[-config.performance_log_interval:])
        avg_preprocess = np.mean(self.preprocessing_times[-config.performance_log_interval:])
        avg_latency = np.mean(self.total_latencies[-config.performance_log_interval:])
        
        runtime = time.time() - self.start_time
        throughput = self.throughput_counter / runtime
        
        self.logger.info(
            f"Performance Stats - "
            f"Avg Inference: {avg_inference:.1f}ms, "
            f"Avg Preprocess: {avg_preprocess:.1f}ms, "
            f"Avg Total: {avg_latency:.1f}ms, "
            f"Throughput: {throughput:.1f} Hz"
        )
    
    def get_current_stats(self) -> Dict[str, float]:
        """Get current performance statistics"""
        if not self.inference_times:
            return {}
            
        return {
            "avg_inference_ms": np.mean(self.inference_times),
            "avg_preprocessing_ms": np.mean(self.preprocessing_times),
            "avg_total_latency_ms": np.mean(self.total_latencies),
            "max_latency_ms": np.max(self.total_latencies),
            "min_latency_ms": np.min(self.total_latencies),
            "throughput_hz": self.throughput_counter / (time.time() - self.start_time),
            "latency_compliance": np.mean([l <= config.max_latency_ms for l in self.total_latencies]) * 100
        }

# Global performance monitor
performance_monitor = PerformanceMonitor()

# -----------------------------
# Audio Data Structures
# -----------------------------
@dataclass
class AudioChunk:
    """Container for audio data with metadata"""
    data: np.ndarray
    timestamp: float
    sample_rate: int
    chunk_id: int = 0

@dataclass 
class DetectionResult:
    """Container for detection results with performance metrics"""
    timestamp: float
    event_type: str
    confidence: float
    anomaly_probability: float
    is_anomaly: bool
    preprocessing_time_ms: float
    inference_time_ms: float
    total_latency_ms: float
    spectrogram: Optional[np.ndarray] = None
    raw_prediction: Optional[np.ndarray] = None

# -----------------------------
# Abstract Base Classes for Modular Architecture
# -----------------------------
class AudioSource(ABC):
    """Abstract base class for audio data sources"""
    
    @abstractmethod
    def start_streaming(self) -> bool:
        """Start audio streaming"""
        pass
    
    @abstractmethod
    def stop_streaming(self) -> bool:
        """Stop audio streaming"""
        pass
    
    @abstractmethod
    def get_audio_chunk(self) -> Optional[AudioChunk]:
        """Get next audio chunk"""
        pass

class AudioProcessor(ABC):
    """Abstract base class for audio preprocessing"""
    
    @abstractmethod
    def process_chunk(self, chunk: AudioChunk) -> np.ndarray:
        """Process audio chunk to model input format"""
        pass

class AnomalyDetector(ABC):
    """Abstract base class for anomaly detection models"""
    
    @abstractmethod
    def predict(self, processed_audio: np.ndarray) -> DetectionResult:
        """Perform anomaly detection"""
        pass
    
    @abstractmethod
    def load_model(self, model_path: str) -> bool:
        """Load detection model"""
        pass

# -----------------------------
# Concrete Implementations
# -----------------------------
class HydrophoneSimulator(AudioSource):
    """Simulated hydrophone audio source for testing"""
    
    def __init__(self, audio_file: Optional[str] = None):
        self.audio_file = audio_file
        self.is_streaming = False
        self.audio_data = None
        self.current_position = 0
        self.chunk_counter = 0
        self.logger = logging.getLogger("HydrophoneSimulator")
        
    def start_streaming(self) -> bool:
        """Start simulated audio streaming"""
        try:
            if self.audio_file and Path(self.audio_file).exists():
                self.audio_data, sr = sf.read(self.audio_file)
                if sr != config.sample_rate:
                    self.audio_data = librosa.resample(self.audio_data, orig_sr=sr, target_sr=config.sample_rate)
                self.logger.info(f"Loaded audio file: {self.audio_file}")
            else:
                # Generate synthetic underwater audio
                self._generate_synthetic_audio()
                self.logger.info("Generated synthetic underwater audio")
            
            self.is_streaming = True
            self.current_position = 0
            self.chunk_counter = 0
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to start streaming: {e}")
            return False
    
    def stop_streaming(self) -> bool:
        """Stop audio streaming"""
        self.is_streaming = False
        return True
    
    def get_audio_chunk(self) -> Optional[AudioChunk]:
        """Get next audio chunk from simulated source"""
        if not self.is_streaming or self.audio_data is None:
            return None
            
        chunk_size = config.chunk_samples
        
        # Check if we have enough data
        if self.current_position + chunk_size > len(self.audio_data):
            # Loop back to beginning for continuous simulation
            self.current_position = 0
            
        # Extract chunk
        chunk_data = self.audio_data[self.current_position:self.current_position + chunk_size]
        timestamp = time.time()
        
        # Create chunk object
        chunk = AudioChunk(
            data=chunk_data,
            timestamp=timestamp,
            sample_rate=config.sample_rate,
            chunk_id=self.chunk_counter
        )
        
        # Update position and counter
        self.current_position += chunk_size
        self.chunk_counter += 1
        
        return chunk
    
    def _generate_synthetic_audio(self):
        """Generate synthetic underwater audio for testing"""
        duration = 300  # 5 minutes of test audio
        total_samples = int(duration * config.sample_rate)
        
        # Base ocean noise
        self.audio_data = 0.02 * np.random.randn(total_samples)
        
        # Add periodic events
        t = np.linspace(0, duration, total_samples)
        
        # Ship engine (low frequency)
        ship_freq = 50
        ship_signal = 0.1 * np.sin(2 * np.pi * ship_freq * t)
        self.audio_data += ship_signal
        
        # Random anomaly events
        for _ in range(20):  # 20 anomaly events
            start_time = np.random.uniform(0, duration - 4)
            start_idx = int(start_time * config.sample_rate)
            
            if np.random.random() > 0.5:
                # Drone sound
                drone_freq = np.random.choice([1200, 1500, 1800])
                event_duration = 2.0
                event_samples = int(event_duration * config.sample_rate)
                event_t = np.linspace(0, event_duration, event_samples)
                
                buzz = 0.3 * np.sin(2 * np.pi * drone_freq * event_t)
                modulation = 1 + 0.2 * np.sin(2 * np.pi * 5 * event_t)
                drone_sound = buzz * modulation
                
                end_idx = min(start_idx + event_samples, total_samples)
                self.audio_data[start_idx:end_idx] += drone_sound[:end_idx-start_idx]
            else:
                # Explosion sound
                explosion_samples = int(0.5 * config.sample_rate)
                explosion = 2.0 * np.random.randn(explosion_samples) * np.hanning(explosion_samples)
                
                end_idx = min(start_idx + explosion_samples, total_samples)
                self.audio_data[start_idx:end_idx] += explosion[:end_idx-start_idx]

class OptimizedAudioProcessor(AudioProcessor):
    """Optimized audio processor for sub-100ms latency"""
    
    def __init__(self):
        self.logger = logging.getLogger("AudioProcessor")
        self.buffer = np.zeros(config.audio_samples)
        
    def process_chunk(self, chunk: AudioChunk) -> np.ndarray:
        """Process audio chunk to mel spectrogram with optimized parameters"""
        start_time = time.time()
        
        # Update circular buffer
        chunk_size = len(chunk.data)
        self.buffer[:-chunk_size] = self.buffer[chunk_size:]
        self.buffer[-chunk_size:] = chunk.data
        
        # Compute mel spectrogram with optimized parameters
        mel_spec = librosa.feature.melspectrogram(
            y=self.buffer,
            sr=config.sample_rate,
            n_mels=config.n_mels,
            hop_length=config.hop_length,
            n_fft=config.n_fft
        )
        
        # Convert to dB and normalize
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Add channel dimension for model input
        mel_input = mel_db[np.newaxis, ..., np.newaxis]
        
        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        
        return mel_input, mel_db, processing_time

class TensorFlowAnomalyDetector(AnomalyDetector):
    """TensorFlow-based anomaly detector with model optimization"""
    
    def __init__(self):
        self.model = None
        self.tflite_interpreter = None
        self.use_tflite = False
        self.logger = logging.getLogger("AnomalyDetector")
        
    def load_model(self, model_path: str, use_tflite: bool = False) -> bool:
        """Load TensorFlow or TensorFlow Lite model"""
        try:
            if use_tflite and Path(config.tflite_model_path).exists():
                # Load TensorFlow Lite model for faster inference
                self.tflite_interpreter = tf.lite.Interpreter(model_path=config.tflite_model_path)
                self.tflite_interpreter.allocate_tensors()
                self.use_tflite = True
                self.logger.info(f"Loaded TensorFlow Lite model: {config.tflite_model_path}")
            else:
                # Load full TensorFlow model
                self.model = tf.keras.models.load_model(model_path)
                self.use_tflite = False
                self.logger.info(f"Loaded TensorFlow model: {model_path}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            return False
    
    def predict(self, processed_audio: np.ndarray) -> Tuple[np.ndarray, float]:
        """Perform optimized anomaly detection"""
        start_time = time.time()
        
        try:
            if self.use_tflite and self.tflite_interpreter:
                # TensorFlow Lite inference
                input_details = self.tflite_interpreter.get_input_details()
                output_details = self.tflite_interpreter.get_output_details()
                
                self.tflite_interpreter.set_tensor(input_details[0]['index'], processed_audio.astype(np.float32))
                self.tflite_interpreter.invoke()
                prediction = self.tflite_interpreter.get_tensor(output_details[0]['index'])[0]
            else:
                # Full TensorFlow inference
                prediction = self.model.predict(processed_audio, verbose=0)[0]
            
            inference_time = (time.time() - start_time) * 1000  # Convert to ms
            return prediction, inference_time
            
        except Exception as e:
            self.logger.error(f"Prediction error: {e}")
            return np.array([0.5, 0.5]), 0.0

# -----------------------------
# Real-time Processing Engine
# -----------------------------
class RealTimeAcousticEngine:
    """Main real-time processing engine with sub-100ms latency"""
    
    def __init__(self, audio_source: AudioSource, audio_processor: AudioProcessor, 
                 anomaly_detector: AnomalyDetector):
        self.audio_source = audio_source
        self.audio_processor = audio_processor
        self.anomaly_detector = anomaly_detector
        
        # Threading and queues for real-time processing
        self.processing_thread = None
        self.is_running = False
        self.result_queue = queue.Queue(maxsize=1000)
        self.spectrogram_queue = queue.Queue(maxsize=config.spectrogram_history)
        
        # Callbacks for real-time updates
        self.detection_callbacks = []
        
        self.logger = logging.getLogger("RealTimeEngine")
    
    def add_detection_callback(self, callback: Callable[[DetectionResult], None]):
        """Add callback for real-time detection results"""
        self.detection_callbacks.append(callback)
    
    def start_processing(self) -> bool:
        """Start real-time processing"""
        if self.is_running:
            return True
            
        # Start audio source
        if not self.audio_source.start_streaming():
            self.logger.error("Failed to start audio source")
            return False
        
        # Reset performance monitoring
        performance_monitor.reset_metrics()
        
        # Start processing thread
        self.is_running = True
        self.processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
        self.processing_thread.start()
        
        self.logger.info("Real-time processing started")
        return True
    
    def stop_processing(self) -> bool:
        """Stop real-time processing"""
        self.is_running = False
        
        if self.processing_thread:
            self.processing_thread.join(timeout=5.0)
        
        self.audio_source.stop_streaming()
        self.logger.info("Real-time processing stopped")
        return True
    
    def _processing_loop(self):
        """Main processing loop optimized for sub-100ms latency"""
        while self.is_running:
            try:
                # Get audio chunk
                chunk = self.audio_source.get_audio_chunk()
                if chunk is None:
                    time.sleep(0.001)  # 1ms sleep to prevent busy waiting
                    continue
                
                # Record start time for latency measurement
                processing_start = time.time()
                
                # Process audio
                mel_input, mel_spectrogram, preprocess_time = self.audio_processor.process_chunk(chunk)
                
                # Perform detection
                prediction, inference_time = self.anomaly_detector.predict(mel_input)
                
                # Calculate total latency
                total_latency = (time.time() - processing_start) * 1000
                
                # Interpret results (assuming binary classification)
                if len(prediction) >= 2:
                    anomaly_prob = prediction[1]
                    confidence = max(prediction)
                    is_anomaly = anomaly_prob > config.anomaly_threshold
                    event_type = "ANOMALY" if is_anomaly else "NORMAL"
                else:
                    anomaly_prob = prediction[0]
                    confidence = prediction[0]
                    is_anomaly = anomaly_prob > config.anomaly_threshold
                    event_type = "ANOMALY" if is_anomaly else "NORMAL"
                
                # Create detection result
                result = DetectionResult(
                    timestamp=chunk.timestamp,
                    event_type=event_type,
                    confidence=float(confidence),
                    anomaly_probability=float(anomaly_prob),
                    is_anomaly=is_anomaly,
                    preprocessing_time_ms=preprocess_time,
                    inference_time_ms=inference_time,
                    total_latency_ms=total_latency,
                    spectrogram=mel_spectrogram.copy(),
                    raw_prediction=prediction.copy()
                )
                
                # Record performance metrics
                performance_monitor.record_inference(preprocess_time, inference_time, total_latency)
                
                # Add to result queue
                if not self.result_queue.full():
                    self.result_queue.put(result)
                
                # Add spectrogram to queue
                if not self.spectrogram_queue.full():
                    self.spectrogram_queue.put((chunk.timestamp, mel_spectrogram))
                else:
                    # Remove oldest spectrogram
                    try:
                        self.spectrogram_queue.get_nowait()
                        self.spectrogram_queue.put((chunk.timestamp, mel_spectrogram))
                    except queue.Empty:
                        pass
                
                # Call detection callbacks
                for callback in self.detection_callbacks:
                    try:
                        callback(result)
                    except Exception as e:
                        self.logger.error(f"Callback error: {e}")
                
            except Exception as e:
                self.logger.error(f"Processing error: {e}")
                time.sleep(0.01)  # 10ms delay on error
    
    def get_latest_results(self, max_results: int = 10) -> List[DetectionResult]:
        """Get latest detection results"""
        results = []
        try:
            while len(results) < max_results and not self.result_queue.empty():
                results.append(self.result_queue.get_nowait())
        except queue.Empty:
            pass
        return results
    
    def get_latest_spectrograms(self, max_spectrograms: int = 10) -> List[Tuple[float, np.ndarray]]:
        """Get latest spectrograms"""
        spectrograms = []
        temp_list = []
        
        # Get all spectrograms without removing them
        try:
            while not self.spectrogram_queue.empty():
                temp_list.append(self.spectrogram_queue.get_nowait())
        except queue.Empty:
            pass
        
        # Put them back and return the latest ones
        for item in temp_list:
            if not self.spectrogram_queue.full():
                self.spectrogram_queue.put(item)
        
        return temp_list[-max_spectrograms:] if temp_list else []

# -----------------------------
# Model Management System
# -----------------------------
class ModelManager:
    """Handles model saving, loading, and deployment optimization"""
    
    def __init__(self):
        self.logger = logging.getLogger("ModelManager")
    
    def save_checkpoint(self, model: tf.keras.Model, checkpoint_name: str, metadata: Dict = None) -> bool:
        """Save model checkpoint with metadata"""
        try:
            checkpoint_path = Path(f"checkpoints/{checkpoint_name}")
            checkpoint_path.mkdir(parents=True, exist_ok=True)
            
            # Save model
            model_path = checkpoint_path / "model.h5"
            model.save(str(model_path))
            
            # Save metadata
            if metadata:
                metadata_path = checkpoint_path / "metadata.json"
                with open(metadata_path, 'w') as f:
                    json.dump(metadata, f, indent=2, default=str)
            
            self.logger.info(f"Checkpoint saved: {checkpoint_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save checkpoint: {e}")
            return False
    
    def load_checkpoint(self, checkpoint_name: str) -> Tuple[Optional[tf.keras.Model], Optional[Dict]]:
        """Load model checkpoint with metadata"""
        try:
            checkpoint_path = Path(f"checkpoints/{checkpoint_name}")
            model_path = checkpoint_path / "model.h5"
            metadata_path = checkpoint_path / "metadata.json"
            
            # Load model
            model = tf.keras.models.load_model(str(model_path))
            
            # Load metadata
            metadata = None
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
            
            self.logger.info(f"Checkpoint loaded: {checkpoint_path}")
            return model, metadata
            
        except Exception as e:
            self.logger.error(f"Failed to load checkpoint: {e}")
            return None, None
    
    def optimize_for_edge_deployment(self, model: tf.keras.Model, optimization_type: str = "tflite") -> bool:
        """Optimize model for edge deployment"""
        try:
            if optimization_type == "tflite":
                return self._convert_to_tflite(model)
            elif optimization_type == "onnx":
                return self._convert_to_onnx(model)
            else:
                self.logger.error(f"Unsupported optimization type: {optimization_type}")
                return False
                
        except Exception as e:
            self.logger.error(f"Edge optimization failed: {e}")
            return False
    
    def _convert_to_tflite(self, model: tf.keras.Model) -> bool:
        """Convert model to TensorFlow Lite"""
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            
            # Enable quantization for better performance
            converter.target_spec.supported_types = [tf.float16]
            
            tflite_model = converter.convert()
            
            # Save TFLite model
            with open(config.tflite_model_path, 'wb') as f:
                f.write(tflite_model)
            
            # Benchmark performance
            original_size = model.count_params() * 4 / 1024  # Rough KB estimate
            tflite_size = len(tflite_model) / 1024
            
            self.logger.info(f"TensorFlow Lite conversion successful")
            self.logger.info(f"Size reduction: {original_size:.1f}KB -> {tflite_size:.1f}KB")
            
            return True
            
        except Exception as e:
            self.logger.error(f"TensorFlow Lite conversion failed: {e}")
            return False
    
    def _convert_to_onnx(self, model: tf.keras.Model) -> bool:
        """Convert model to ONNX format"""
        try:
            # This would require tf2onnx library
            # Implementation placeholder for ONNX conversion
            self.logger.warning("ONNX conversion not implemented. Install tf2onnx for ONNX support.")
            return False
            
        except Exception as e:
            self.logger.error(f"ONNX conversion failed: {e}")
            return False

# -----------------------------
# System Factory for Easy Integration
# -----------------------------
class RealTimeSystemFactory:
    """Factory class for creating and configuring the real-time system"""
    
    @staticmethod
    def create_default_system(audio_file: Optional[str] = None, use_tflite: bool = False) -> RealTimeAcousticEngine:
        """Create default real-time system with optimized components"""
        
        # Create audio source
        audio_source = HydrophoneSimulator(audio_file)
        
        # Create audio processor
        audio_processor = OptimizedAudioProcessor()
        
        # Create anomaly detector
        anomaly_detector = TensorFlowAnomalyDetector()
        
        # Load model
        model_path = config.model_path
        if not anomaly_detector.load_model(model_path, use_tflite=use_tflite):
            raise RuntimeError(f"Failed to load model: {model_path}")
        
        # Create real-time engine
        engine = RealTimeAcousticEngine(audio_source, audio_processor, anomaly_detector)
        
        return engine
    
    @staticmethod
    def create_hydrophone_system(device_config: Dict) -> RealTimeAcousticEngine:
        """Create system for real hydrophone integration"""
        # This would be implemented for actual hydrophone hardware
        # Placeholder for real hydrophone integration
        raise NotImplementedError("Real hydrophone integration not implemented yet")

# Global model manager instance
model_manager = ModelManager()

if __name__ == "__main__":
    # Example usage
    print("🌊 Real-time Underwater Acoustic Anomaly Detection System")
    print("=" * 60)
    
    try:
        # Create real-time system
        system = RealTimeSystemFactory.create_default_system()
        
        # Add simple callback for demonstration
        def detection_callback(result: DetectionResult):
            status = "🚨 ANOMALY" if result.is_anomaly else "✅ NORMAL"
            print(f"{status} | Conf: {result.confidence:.3f} | Latency: {result.total_latency_ms:.1f}ms")
        
        system.add_detection_callback(detection_callback)
        
        # Start processing
        print("Starting real-time processing...")
        system.start_processing()
        
        # Run for demonstration
        time.sleep(30)
        
        # Stop processing
        system.stop_processing()
        
        # Show performance stats
        stats = performance_monitor.get_current_stats()
        print("\nPerformance Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value:.2f}")
        
    except Exception as e:
        print(f"❌ Error: {e}")