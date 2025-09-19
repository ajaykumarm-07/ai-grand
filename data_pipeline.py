"""
Data Pipeline for Real-time Underwater Acoustic Streaming and Preprocessing

This module handles streaming data ingestion from hydrophones, real-time preprocessing,
and data pipeline management for the underwater acoustic anomaly detection system.
"""

import asyncio
import numpy as np
import librosa
import threading
import queue
from typing import Dict, List, Optional, Tuple, Callable, Any
from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path

# Import hydrophone integration components
from hydrophone_integration import (
    HydrophoneManager, AudioChunk, SensorConfiguration,
    SensorFactory, SensorConfigurationLoader
)


@dataclass
class ProcessedAudioChunk:
    """Processed audio data ready for inference"""
    sensor_id: str
    timestamp: datetime
    features: np.ndarray  # Mel spectrogram or other features
    raw_audio: np.ndarray
    sample_rate: int
    metadata: Dict[str, Any]


class AudioPreprocessor:
    """Real-time audio preprocessing for acoustic anomaly detection"""
    
    def __init__(self, config: Dict[str, Any]):
        self.sample_rate = config.get('sample_rate', 48000)
        self.n_mels = config.get('n_mels', 128)
        self.n_fft = config.get('n_fft', 2048)
        self.hop_length = config.get('hop_length', 512)
        self.win_length = config.get('win_length', 2048)
        self.target_length = config.get('target_length', 94)  # For 1-second clips
        
        # Normalization parameters
        self.normalize = config.get('normalize', True)
        self.mean = None
        self.std = None
        
        logging.info(f"AudioPreprocessor initialized with sample_rate={self.sample_rate}")
    
    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Extract mel spectrogram features from audio"""
        try:
            # Ensure audio is 1D
            if len(audio.shape) > 1:
                audio = audio.flatten()
            
            # Convert to float32 and normalize
            audio = audio.astype(np.float32)
            if np.max(np.abs(audio)) > 0:
                audio = audio / np.max(np.abs(audio))
            
            # Extract mel spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=self.sample_rate,
                n_mels=self.n_mels,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length
            )
            
            # Convert to log scale
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Ensure consistent shape
            if mel_spec_db.shape[1] < self.target_length:
                # Pad with zeros
                pad_width = self.target_length - mel_spec_db.shape[1]
                mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), mode='constant')
            elif mel_spec_db.shape[1] > self.target_length:
                # Truncate
                mel_spec_db = mel_spec_db[:, :self.target_length]
            
            # Normalize if enabled
            if self.normalize:
                if self.mean is not None and self.std is not None:
                    mel_spec_db = (mel_spec_db - self.mean) / (self.std + 1e-8)
                else:
                    # Calculate statistics for first-time normalization
                    self.mean = np.mean(mel_spec_db)
                    self.std = np.std(mel_spec_db)
                    mel_spec_db = (mel_spec_db - self.mean) / (self.std + 1e-8)
            
            return mel_spec_db
            
        except Exception as e:
            logging.error(f"Error extracting mel spectrogram: {e}")
            # Return zero features as fallback
            return np.zeros((self.n_mels, self.target_length))
    
    def process_audio_chunk(self, chunk: AudioChunk) -> ProcessedAudioChunk:
        """Process raw audio chunk into features"""
        try:
            # Extract features
            features = self.extract_mel_spectrogram(chunk.data)
            
            # Add channel dimension for model compatibility
            features = np.expand_dims(features, axis=0)  # Shape: (1, n_mels, time)
            
            return ProcessedAudioChunk(
                sensor_id=chunk.sensor_id,
                timestamp=chunk.timestamp,
                features=features,
                raw_audio=chunk.data,
                sample_rate=chunk.sample_rate,
                metadata=chunk.metadata
            )
            
        except Exception as e:
            logging.error(f"Error processing audio chunk: {e}")
            # Return zero features as fallback
            zero_features = np.zeros((1, self.n_mels, self.target_length))
            return ProcessedAudioChunk(
                sensor_id=chunk.sensor_id,
                timestamp=chunk.timestamp,
                features=zero_features,
                raw_audio=chunk.data,
                sample_rate=chunk.sample_rate,
                metadata={'error': str(e)}
            )


class StreamingDataPipeline:
    """Main data pipeline for streaming underwater acoustic data"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.hydrophone_manager = None
        self.preprocessor = AudioPreprocessor(config)
        
        # Data queues
        self.raw_queue = queue.Queue(maxsize=config.get('raw_queue_size', 100))
        self.processed_queue = queue.Queue(maxsize=config.get('processed_queue_size', 50))
        
        # Processing threads
        self.processing_thread = None
        self.running = False
        
        # Callbacks for processed data
        self.data_callbacks: List[Callable[[ProcessedAudioChunk], None]] = []
        
        logging.info("StreamingDataPipeline initialized")
    
    def add_data_callback(self, callback: Callable[[ProcessedAudioChunk], None]):
        """Add callback for processed audio data"""
        self.data_callbacks.append(callback)
        logging.info(f"Added data callback: {callback.__name__}")
    
    def setup_hydrophones(self, sensor_config_file: str = "sensor_config.yaml"):
        """Setup hydrophone sensors from configuration"""
        try:
            # Create default config if it doesn't exist
            if not Path(sensor_config_file).exists():
                SensorConfigurationLoader.create_sample_config(sensor_config_file)
                logging.info(f"Created sample sensor config: {sensor_config_file}")
            
            # Load sensor configurations
            configurations = SensorConfigurationLoader.load_from_yaml(sensor_config_file)
            
            # Create hydrophone manager
            self.hydrophone_manager = HydrophoneManager()
            
            # Add sensors
            for config in configurations:
                try:
                    sensor = SensorFactory.create_sensor(config)
                    self.hydrophone_manager.add_sensor(sensor)
                    logging.info(f"Added sensor: {config.sensor_id}")
                except Exception as e:
                    logging.error(f"Failed to add sensor {config.sensor_id}: {e}")
            
            # Add data callback to receive raw audio
            self.hydrophone_manager.add_data_callback(self._on_raw_audio_data)
            
            return len(self.hydrophone_manager.sensors)
            
        except Exception as e:
            logging.error(f"Error setting up hydrophones: {e}")
            return 0
    
    def _on_raw_audio_data(self, chunk: AudioChunk):
        """Callback for raw audio data from hydrophones"""
        try:
            if not self.raw_queue.full():
                self.raw_queue.put(chunk, block=False)
            else:
                logging.warning("Raw audio queue is full, dropping chunk")
        except Exception as e:
            logging.error(f"Error handling raw audio data: {e}")
    
    def _processing_worker(self):
        """Background worker for audio processing"""
        logging.info("Audio processing worker started")
        
        while self.running:
            try:
                # Get raw audio chunk
                chunk = self.raw_queue.get(timeout=1.0)
                
                # Process the chunk
                processed_chunk = self.preprocessor.process_audio_chunk(chunk)
                
                # Add to processed queue
                if not self.processed_queue.full():
                    self.processed_queue.put(processed_chunk, block=False)
                    
                    # Call registered callbacks
                    for callback in self.data_callbacks:
                        try:
                            callback(processed_chunk)
                        except Exception as e:
                            logging.error(f"Error in data callback: {e}")
                else:
                    logging.warning("Processed audio queue is full, dropping chunk")
                
            except queue.Empty:
                continue
            except Exception as e:
                logging.error(f"Error in processing worker: {e}")
        
        logging.info("Audio processing worker stopped")
    
    async def start(self):
        """Start the data pipeline"""
        try:
            logging.info("Starting data pipeline...")
            
            # Connect to hydrophones
            if self.hydrophone_manager:
                connection_results = await self.hydrophone_manager.connect_all()
                connected = sum(connection_results.values())
                logging.info(f"Connected to {connected} hydrophone sensors")
                
                # Calibrate sensors
                calibration_results = await self.hydrophone_manager.calibrate_all()
                calibrated = sum(calibration_results.values())
                logging.info(f"Calibrated {calibrated} sensors")
                
                # Start data collection
                await self.hydrophone_manager.start_data_collection()
            
            # Start processing thread
            self.running = True
            self.processing_thread = threading.Thread(target=self._processing_worker, daemon=True)
            self.processing_thread.start()
            
            logging.info("Data pipeline started successfully")
            
        except Exception as e:
            logging.error(f"Error starting data pipeline: {e}")
            await self.stop()
    
    async def stop(self):
        """Stop the data pipeline"""
        try:
            logging.info("Stopping data pipeline...")
            
            # Stop processing
            self.running = False
            if self.processing_thread:
                self.processing_thread.join(timeout=2.0)
            
            # Stop hydrophone data collection
            if self.hydrophone_manager:
                await self.hydrophone_manager.stop_data_collection()
                await self.hydrophone_manager.disconnect_all()
            
            logging.info("Data pipeline stopped")
            
        except Exception as e:
            logging.error(f"Error stopping data pipeline: {e}")
    
    def get_processed_chunk(self, timeout: float = 1.0) -> Optional[ProcessedAudioChunk]:
        """Get next processed audio chunk"""
        try:
            return self.processed_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get current pipeline status"""
        status = {
            'running': self.running,
            'raw_queue_size': self.raw_queue.qsize(),
            'processed_queue_size': self.processed_queue.qsize(),
            'connected_sensors': 0,
            'sensors': []
        }
        
        if self.hydrophone_manager:
            status['connected_sensors'] = len(self.hydrophone_manager.sensors)
            status['sensors'] = list(self.hydrophone_manager.configurations.keys())
        
        return status


class SimulatedDataSource:
    """Simulated audio data source for testing and development"""
    
    def __init__(self, config: Dict[str, Any]):
        self.sample_rate = config.get('sample_rate', 48000)
        self.chunk_duration = config.get('chunk_duration', 1.0)  # seconds
        self.chunk_size = int(self.sample_rate * self.chunk_duration)
        self.anomaly_probability = config.get('anomaly_probability', 0.1)
        self.running = False
        self.data_callback = None
        self.generation_thread = None
        
        logging.info("SimulatedDataSource initialized")
    
    def set_data_callback(self, callback: Callable[[AudioChunk], None]):
        """Set callback for generated audio data"""
        self.data_callback = callback
    
    def _generate_normal_audio(self) -> np.ndarray:
        """Generate normal ambient ocean noise"""
        # Generate pink noise (1/f noise)
        white_noise = np.random.randn(self.chunk_size)
        
        # Apply 1/f frequency response
        freqs = np.fft.fftfreq(self.chunk_size, 1/self.sample_rate)
        freqs[0] = 1  # Avoid division by zero
        pink_filter = 1.0 / np.sqrt(np.abs(freqs))
        pink_filter[0] = 0  # DC component
        
        # Apply filter
        white_fft = np.fft.fft(white_noise)
        pink_fft = white_fft * pink_filter
        pink_noise = np.real(np.fft.ifft(pink_fft))
        
        # Normalize
        pink_noise = pink_noise / np.max(np.abs(pink_noise)) * 0.5
        
        return pink_noise.astype(np.int16)
    
    def _generate_anomaly_audio(self) -> np.ndarray:
        """Generate anomalous audio (drone or explosion signature)"""
        t = np.linspace(0, self.chunk_duration, self.chunk_size)
        
        if np.random.random() > 0.5:
            # Drone signature: modulated sine wave
            carrier_freq = np.random.choice([1200, 1500, 1800])  # Hz
            mod_freq = 5  # Hz modulation
            
            # Natural amplitude modulation
            audio = (1 + 0.3 * np.sin(2 * np.pi * mod_freq * t)) * \
                   np.sin(2 * np.pi * carrier_freq * t)
        else:
            # Explosion signature: decaying broadband noise
            decay_factor = np.exp(-5 * t)
            noise = np.random.randn(self.chunk_size)
            audio = decay_factor * noise
        
        # Add some background noise
        background = self._generate_normal_audio() * 0.2
        audio = audio * 0.8 + background * 0.2
        
        # Normalize and convert to int16
        audio = audio / np.max(np.abs(audio)) * 32767 * 0.7
        return audio.astype(np.int16)
    
    def _generation_worker(self):
        """Background worker for generating simulated audio"""
        logging.info("Simulated audio generation started")
        
        chunk_interval = self.chunk_duration * 0.1  # 100ms intervals for 1s chunks
        
        while self.running:
            try:
                # Generate audio chunk
                if np.random.random() < self.anomaly_probability:
                    audio_data = self._generate_anomaly_audio()
                    audio_type = "anomaly"
                else:
                    audio_data = self._generate_normal_audio()
                    audio_type = "normal"
                
                # Create audio chunk
                chunk = AudioChunk(
                    sensor_id="simulated_sensor",
                    timestamp=datetime.now(),
                    sample_rate=self.sample_rate,
                    channels=1,
                    data=audio_data,
                    metadata={'type': audio_type, 'source': 'simulation'}
                )
                
                # Call callback if set
                if self.data_callback:
                    self.data_callback(chunk)
                
                # Wait for next chunk
                asyncio.sleep(chunk_interval)
                
            except Exception as e:
                logging.error(f"Error generating simulated audio: {e}")
        
        logging.info("Simulated audio generation stopped")
    
    async def start(self):
        """Start generating simulated audio"""
        self.running = True
        self.generation_thread = threading.Thread(target=self._generation_worker, daemon=True)
        self.generation_thread.start()
        logging.info("Simulated data source started")
    
    async def stop(self):
        """Stop generating simulated audio"""
        self.running = False
        if self.generation_thread:
            self.generation_thread.join(timeout=1.0)
        logging.info("Simulated data source stopped")


def create_data_pipeline(config: Dict[str, Any], use_simulation: bool = False) -> StreamingDataPipeline:
    """Create and configure data pipeline"""
    pipeline = StreamingDataPipeline(config)
    
    if use_simulation:
        # Setup simulated data source
        sim_source = SimulatedDataSource(config)
        sim_source.set_data_callback(pipeline._on_raw_audio_data)
        
        # Override start method to include simulation
        original_start = pipeline.start
        
        async def start_with_simulation():
            await sim_source.start()
            await original_start()
        
        pipeline.start = start_with_simulation
        pipeline.sim_source = sim_source
    else:
        # Setup real hydrophones
        pipeline.setup_hydrophones()
    
    return pipeline


# Example usage and testing
async def test_data_pipeline():
    """Test the data pipeline with simulated data"""
    config = {
        'sample_rate': 48000,
        'n_mels': 128,
        'chunk_duration': 1.0,
        'anomaly_probability': 0.2,
        'raw_queue_size': 100,
        'processed_queue_size': 50
    }
    
    # Create pipeline with simulation
    pipeline = create_data_pipeline(config, use_simulation=True)
    
    # Add data callback to monitor processed data
    def data_callback(chunk: ProcessedAudioChunk):
        print(f"Processed chunk from {chunk.sensor_id}: "
              f"features shape {chunk.features.shape}, "
              f"timestamp {chunk.timestamp}")
    
    pipeline.add_data_callback(data_callback)
    
    # Start pipeline
    await pipeline.start()
    
    # Run for a short time
    await asyncio.sleep(10)
    
    # Check status
    status = pipeline.get_pipeline_status()
    print(f"Pipeline status: {status}")
    
    # Stop pipeline
    await pipeline.stop()


if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Run test
    asyncio.run(test_data_pipeline())