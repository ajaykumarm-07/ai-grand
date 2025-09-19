"""
Real-time Inference Engine for Underwater Acoustic Anomaly Detection

This module provides real-time classification capabilities with sub-100ms latency
for the underwater acoustic anomaly detection system.
"""

import time
import threading
import queue
import numpy as np
from typing import Dict, Any, Optional, Callable, List
from dataclasses import dataclass
from datetime import datetime
import logging

# Import our modules
from data_pipeline import ProcessedAudioChunk, StreamingDataPipeline
from model import ModelManager, create_model_manager
from monitor import PerformanceTracker, create_performance_tracker


@dataclass
class InferenceResult:
    """Result of real-time inference"""
    sensor_id: str
    timestamp: datetime
    class_id: int
    class_name: str
    confidence: float
    is_anomaly: bool
    inference_time_ms: float
    features_shape: tuple
    metadata: Dict[str, Any]


class RealTimeInferenceEngine:
    """Real-time inference engine with sub-100ms latency"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model_manager = None
        self.performance_tracker = None
        
        # Inference parameters
        self.target_latency_ms = config.get('target_latency_ms', 100)
        self.batch_size = config.get('batch_size', 1)
        self.confidence_threshold = config.get('confidence_threshold', 0.5)
        
        # Processing queues
        self.input_queue = queue.Queue(maxsize=config.get('input_queue_size', 50))
        self.output_queue = queue.Queue(maxsize=config.get('output_queue_size', 100))
        
        # Threading
        self.inference_thread = None
        self.running = False
        
        # Callbacks for results
        self.result_callbacks: List[Callable[[InferenceResult], None]] = []
        
        # Performance tracking
        self.inference_times = []
        self.max_inference_history = 1000
        
        logging.info(f"RealTimeInferenceEngine initialized with target latency {self.target_latency_ms}ms")
    
    def setup_model(self, model_config: Dict[str, Any], model_path: Optional[str] = None):
        """Setup model for inference"""
        try:
            self.model_manager = create_model_manager(model_config)
            
            if model_path:
                # Load pretrained model
                self.model_manager.load_model(model_path)
                logging.info(f"Loaded pretrained model from {model_path}")
            else:
                # Build new model (for testing)
                self.model_manager.build_model()
                logging.info("Built new model for inference")
            
            # Setup performance tracker
            self.performance_tracker = create_performance_tracker({
                'target_latency_ms': self.target_latency_ms,
                'track_system_resources': True
            })
            
            model_info = self.model_manager.get_model_info()
            logging.info(f"Model setup complete: {model_info}")
            
        except Exception as e:
            logging.error(f"Error setting up model: {e}")
            raise
    
    def add_result_callback(self, callback: Callable[[InferenceResult], None]):
        """Add callback for inference results"""
        self.result_callbacks.append(callback)
        logging.info(f"Added result callback: {callback.__name__}")
    
    def process_audio_chunk(self, chunk: ProcessedAudioChunk):
        """Process audio chunk for inference"""
        try:
            if not self.input_queue.full():
                self.input_queue.put(chunk, block=False)
            else:
                logging.warning("Input queue full, dropping audio chunk")
                
        except Exception as e:
            logging.error(f"Error processing audio chunk: {e}")
    
    def _inference_worker(self):
        """Background worker for real-time inference"""
        logging.info("Real-time inference worker started")
        
        while self.running:
            try:
                # Get audio chunk from queue
                chunk = self.input_queue.get(timeout=1.0)
                
                # Perform inference with timing
                start_time = time.perf_counter()
                
                # Make prediction
                prediction = self.model_manager.predict(chunk.features)
                
                end_time = time.perf_counter()
                inference_time_ms = (end_time - start_time) * 1000
                
                # Track performance
                self.inference_times.append(inference_time_ms)
                if len(self.inference_times) > self.max_inference_history:
                    self.inference_times = self.inference_times[-self.max_inference_history:]
                
                # Create inference result
                result = InferenceResult(
                    sensor_id=chunk.sensor_id,
                    timestamp=chunk.timestamp,
                    class_id=prediction['class_id'],
                    class_name=prediction['class_name'],
                    confidence=prediction['confidence'],
                    is_anomaly=prediction['is_anomaly'],
                    inference_time_ms=inference_time_ms,
                    features_shape=chunk.features.shape,
                    metadata={
                        'target_latency_ms': self.target_latency_ms,
                        'latency_exceeded': inference_time_ms > self.target_latency_ms,
                        'confidence_threshold': self.confidence_threshold,
                        'above_threshold': prediction['confidence'] > self.confidence_threshold,
                        **chunk.metadata
                    }
                )
                
                # Add to output queue
                if not self.output_queue.full():
                    self.output_queue.put(result, block=False)
                    
                    # Call result callbacks
                    for callback in self.result_callbacks:
                        try:
                            callback(result)
                        except Exception as e:
                            logging.error(f"Error in result callback: {e}")
                else:
                    logging.warning("Output queue full, dropping inference result")
                
                # Track performance metrics
                if self.performance_tracker:
                    self.performance_tracker.track_inference(
                        latency_ms=inference_time_ms,
                        confidence=prediction['confidence'],
                        is_anomaly=prediction['is_anomaly']
                    )
                
                # Log performance warnings
                if inference_time_ms > self.target_latency_ms:
                    logging.warning(f"Inference latency exceeded target: {inference_time_ms:.1f}ms > {self.target_latency_ms}ms")
                
            except queue.Empty:
                continue
            except Exception as e:
                logging.error(f"Error in inference worker: {e}")
        
        logging.info("Real-time inference worker stopped")
    
    def start(self):
        """Start real-time inference"""
        if self.running:
            logging.warning("Inference engine already running")
            return
        
        if self.model_manager is None:
            raise ValueError("Model not setup. Call setup_model() first.")
        
        try:
            logging.info("Starting real-time inference engine...")
            
            # Start inference thread
            self.running = True
            self.inference_thread = threading.Thread(target=self._inference_worker, daemon=True)
            self.inference_thread.start()
            
            # Start performance tracker
            if self.performance_tracker:
                self.performance_tracker.start()
            
            logging.info("Real-time inference engine started successfully")
            
        except Exception as e:
            logging.error(f"Error starting inference engine: {e}")
            self.stop()
    
    def stop(self):
        """Stop real-time inference"""
        if not self.running:
            return
        
        try:
            logging.info("Stopping real-time inference engine...")
            
            # Stop inference thread
            self.running = False
            if self.inference_thread:
                self.inference_thread.join(timeout=2.0)
            
            # Stop performance tracker
            if self.performance_tracker:
                self.performance_tracker.stop()
            
            logging.info("Real-time inference engine stopped")
            
        except Exception as e:
            logging.error(f"Error stopping inference engine: {e}")
    
    def get_next_result(self, timeout: float = 1.0) -> Optional[InferenceResult]:
        """Get next inference result"""
        try:
            return self.output_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        if not self.inference_times:
            return {}
        
        stats = {
            'avg_inference_time_ms': np.mean(self.inference_times),
            'min_inference_time_ms': np.min(self.inference_times),
            'max_inference_time_ms': np.max(self.inference_times),
            'p95_inference_time_ms': np.percentile(self.inference_times, 95),
            'p99_inference_time_ms': np.percentile(self.inference_times, 99),
            'total_inferences': len(self.inference_times),
            'target_latency_ms': self.target_latency_ms,
            'input_queue_size': self.input_queue.qsize(),
            'output_queue_size': self.output_queue.qsize()
        }
        
        # Calculate latency compliance
        exceeded_count = sum(1 for t in self.inference_times if t > self.target_latency_ms)
        stats['latency_compliance_rate'] = (len(self.inference_times) - exceeded_count) / len(self.inference_times)
        
        # Add performance tracker stats if available
        if self.performance_tracker:
            tracker_stats = self.performance_tracker.get_stats()
            stats.update(tracker_stats)
        
        return stats
    
    def get_engine_status(self) -> Dict[str, Any]:
        """Get current engine status"""
        return {
            'running': self.running,
            'model_loaded': self.model_manager is not None,
            'model_info': self.model_manager.get_model_info() if self.model_manager else None,
            'performance_stats': self.get_performance_stats(),
            'target_latency_ms': self.target_latency_ms,
            'confidence_threshold': self.confidence_threshold
        }


class AnomalyAlertSystem:
    """Alert system for anomaly detection"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.alert_threshold = config.get('alert_threshold', 0.7)
        self.alert_cooldown_seconds = config.get('alert_cooldown_seconds', 5.0)
        self.last_alert_time = {}
        
        # Alert callbacks
        self.alert_callbacks: List[Callable[[InferenceResult], None]] = []
        
        logging.info(f"AnomalyAlertSystem initialized with threshold {self.alert_threshold}")
    
    def add_alert_callback(self, callback: Callable[[InferenceResult], None]):
        """Add callback for alerts"""
        self.alert_callbacks.append(callback)
    
    def process_result(self, result: InferenceResult):
        """Process inference result for alerts"""
        try:
            # Check if anomaly detected with sufficient confidence
            if result.is_anomaly and result.confidence >= self.alert_threshold:
                
                # Check cooldown period
                current_time = time.time()
                last_alert = self.last_alert_time.get(result.sensor_id, 0)
                
                if current_time - last_alert >= self.alert_cooldown_seconds:
                    # Trigger alert
                    self._trigger_alert(result)
                    self.last_alert_time[result.sensor_id] = current_time
                
        except Exception as e:
            logging.error(f"Error processing alert: {e}")
    
    def _trigger_alert(self, result: InferenceResult):
        """Trigger anomaly alert"""
        logging.warning(f"ANOMALY ALERT: {result.class_name} detected from {result.sensor_id} "
                       f"with {result.confidence:.2%} confidence at {result.timestamp}")
        
        # Call alert callbacks
        for callback in self.alert_callbacks:
            try:
                callback(result)
            except Exception as e:
                logging.error(f"Error in alert callback: {e}")


class InferenceController:
    """Main controller for real-time inference system"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.data_pipeline = None
        self.inference_engine = None
        self.alert_system = None
        
        # Setup components
        self._setup_components()
        
        logging.info("InferenceController initialized")
    
    def _setup_components(self):
        """Setup all system components"""
        # Create inference engine
        inference_config = self.config.get('inference', {})
        self.inference_engine = RealTimeInferenceEngine(inference_config)
        
        # Create alert system
        alert_config = self.config.get('alerts', {})
        self.alert_system = AnomalyAlertSystem(alert_config)
        
        # Setup callbacks
        self.inference_engine.add_result_callback(self._on_inference_result)
    
    def _on_inference_result(self, result: InferenceResult):
        """Handle inference results"""
        # Process through alert system
        self.alert_system.process_result(result)
        
        # Log significant results
        if result.is_anomaly:
            logging.info(f"Anomaly detected: {result.class_name} "
                        f"({result.confidence:.2%} confidence) "
                        f"from {result.sensor_id}")
    
    def setup_data_pipeline(self, pipeline_config: Dict[str, Any], use_simulation: bool = False):
        """Setup data pipeline"""
        from data_pipeline import create_data_pipeline
        
        self.data_pipeline = create_data_pipeline(pipeline_config, use_simulation)
        
        # Connect pipeline to inference engine
        self.data_pipeline.add_data_callback(self.inference_engine.process_audio_chunk)
        
        logging.info("Data pipeline connected to inference engine")
    
    def setup_model(self, model_config: Dict[str, Any], model_path: Optional[str] = None):
        """Setup model for inference"""
        self.inference_engine.setup_model(model_config, model_path)
    
    def add_alert_callback(self, callback: Callable[[InferenceResult], None]):
        """Add alert callback"""
        self.alert_system.add_alert_callback(callback)
    
    async def start(self):
        """Start the complete inference system"""
        try:
            logging.info("Starting inference system...")
            
            # Start data pipeline
            if self.data_pipeline:
                await self.data_pipeline.start()
            
            # Start inference engine
            self.inference_engine.start()
            
            logging.info("Inference system started successfully")
            
        except Exception as e:
            logging.error(f"Error starting inference system: {e}")
            await self.stop()
    
    async def stop(self):
        """Stop the complete inference system"""
        try:
            logging.info("Stopping inference system...")
            
            # Stop inference engine
            if self.inference_engine:
                self.inference_engine.stop()
            
            # Stop data pipeline
            if self.data_pipeline:
                await self.data_pipeline.stop()
            
            logging.info("Inference system stopped")
            
        except Exception as e:
            logging.error(f"Error stopping inference system: {e}")
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get complete system status"""
        status = {
            'inference_engine': self.inference_engine.get_engine_status() if self.inference_engine else None,
            'data_pipeline': self.data_pipeline.get_pipeline_status() if self.data_pipeline else None,
            'alert_system': {
                'alert_threshold': self.alert_system.alert_threshold,
                'cooldown_seconds': self.alert_system.alert_cooldown_seconds
            } if self.alert_system else None
        }
        
        return status


def create_inference_controller(config: Dict[str, Any]) -> InferenceController:
    """Create inference controller with configuration"""
    return InferenceController(config)


# Example usage and testing
async def test_inference_system():
    """Test the complete inference system"""
    
    # Configuration
    config = {
        'inference': {
            'target_latency_ms': 100,
            'confidence_threshold': 0.7,
            'input_queue_size': 50,
            'output_queue_size': 100
        },
        'data_pipeline': {
            'sample_rate': 48000,
            'n_mels': 128,
            'chunk_duration': 1.0,
            'anomaly_probability': 0.3
        },
        'model': {
            'framework': 'tensorflow',
            'model_type': 'cnn',
            'input_shape': (128, 94, 1)
        },
        'alerts': {
            'alert_threshold': 0.7,
            'alert_cooldown_seconds': 5.0
        }
    }
    
    # Create controller
    controller = create_inference_controller(config)
    
    # Setup components
    controller.setup_data_pipeline(config['data_pipeline'], use_simulation=True)
    controller.setup_model(config['model'])
    
    # Add alert callback
    def alert_callback(result: InferenceResult):
        print(f"🚨 ALERT: {result.class_name} detected with {result.confidence:.2%} confidence!")
    
    controller.add_alert_callback(alert_callback)
    
    # Start system
    await controller.start()
    
    # Run for a while
    import asyncio
    await asyncio.sleep(30)
    
    # Check status
    status = controller.get_system_status()
    print(f"System status: {status}")
    
    # Stop system
    await controller.stop()


if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Run test
    import asyncio
    asyncio.run(test_inference_system())