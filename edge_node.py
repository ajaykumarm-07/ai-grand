#!/usr/bin/env python3
"""
Edge Node for Buoy Hydrophone Deployment

This script runs on edge devices (buoys) for real-time acoustic anomaly detection
with TensorFlow Lite optimization and distributed coordination.

Usage:
    python edge_node.py --model binary_model.tflite --stream hydrophone1.wav
"""

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from datetime import datetime
import json

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from data_pipeline import create_data_pipeline, ProcessedAudioChunk
from model import ModelManager
from sensor_fusion import FusedDetection
from distributed_deployment import create_distributed_deployment_manager
from monitor import create_performance_tracker
from utils import ConfigManager, AudioUtils


class EdgeNode:
    """Edge node for buoy deployment with TFLite optimization"""
    
    def __init__(self, config: dict):
        self.config = config
        self.node_id = config.get('node_id', f"buoy_{int(time.time())}")
        self.model_path = config['model_path']
        self.stream_source = config['stream_source']
        
        # Components
        self.model_manager = None
        self.data_pipeline = None
        self.deployment_manager = None
        self.performance_tracker = None
        
        # Edge optimization
        self.use_tflite = self.model_path.endswith('.tflite')
        self.interpreter = None
        
        # Performance tracking
        self.detection_count = 0
        self.total_latency = 0.0
        
        logging.info(f"EdgeNode {self.node_id} initialized")
    
    async def initialize(self):
        """Initialize edge node components"""
        try:
            logging.info("Initializing edge node...")
            
            # Initialize TensorFlow Lite interpreter
            if self.use_tflite:
                self.interpreter = tf.lite.Interpreter(model_path=self.model_path)
                self.interpreter.allocate_tensors()
                
                # Get input/output details
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                logging.info(f"TFLite model loaded: {self.model_path}")
            else:
                # Regular TensorFlow model
                model_config = {
                    'framework': 'tensorflow',
                    'model_type': 'cnn',
                    'input_shape': (128, 94, 1)
                }
                self.model_manager = ModelManager(model_config)
                self.model_manager.load_model(self.model_path)
                logging.info(f"TensorFlow model loaded: {self.model_path}")
            
            # Initialize data pipeline
            pipeline_config = {
                'sample_rate': 48000,
                'n_mels': 128,
                'chunk_duration': 1.0,
                'use_simulation': self.stream_source == 'simulation'
            }
            
            if self.stream_source != 'simulation':
                # Real audio file streaming
                pipeline_config['audio_file'] = self.stream_source
            
            self.data_pipeline = create_data_pipeline(pipeline_config, 
                                                    use_simulation=(self.stream_source == 'simulation'))
            self.data_pipeline.add_data_callback(self._process_audio_chunk)
            
            # Initialize distributed deployment
            deployment_config = {
                'node': {
                    'node_id': self.node_id,
                    'node_type': 'buoy',
                    'location': self.config.get('location', [40.7128, -74.0060, -10.0]),
                    'ip_address': self.config.get('ip_address', '0.0.0.0'),
                    'port': self.config.get('port', 8080),
                    'capabilities': ['hydrophone', 'processing']
                },
                'cloud': {
                    'sync_enabled': self.config.get('cloud_sync', False),
                    'cloud_endpoint': self.config.get('cloud_endpoint', ''),
                    'api_key': self.config.get('api_key', '')
                },
                'connect_to_nodes': self.config.get('connect_to_nodes', [])
            }
            
            self.deployment_manager = create_distributed_deployment_manager(deployment_config)
            self.deployment_manager.add_detection_callback(self._on_detection_distributed)
            
            # Initialize performance tracking
            perf_config = {
                'target_latency_ms': 100,
                'track_system_resources': True
            }
            self.performance_tracker = create_performance_tracker(perf_config)
            self.performance_tracker.start()
            
            logging.info("Edge node initialization complete")
            
        except Exception as e:
            logging.error(f"Error initializing edge node: {e}")
            raise
    
    def _predict_tflite(self, features: np.ndarray) -> tuple:
        """Perform inference using TensorFlow Lite"""
        try:
            start_time = time.perf_counter()
            
            # Prepare input
            input_data = features.astype(np.float32)
            if len(input_data.shape) == 3:
                input_data = np.expand_dims(input_data, axis=0)
            
            # Set input tensor
            self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
            
            # Run inference
            self.interpreter.invoke()
            
            # Get output
            output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
            
            # Process output for binary classification
            if output_data.shape[-1] == 2:  # Binary classification
                predicted_class = np.argmax(output_data[0])
                confidence = np.max(output_data[0])
            else:
                predicted_class = 1 if output_data[0][0] > 0.5 else 0
                confidence = output_data[0][0] if predicted_class == 1 else 1 - output_data[0][0]
            
            inference_time = (time.perf_counter() - start_time) * 1000  # ms
            
            return predicted_class, confidence, inference_time
            
        except Exception as e:
            logging.error(f"TFLite inference error: {e}")
            return 0, 0.5, 100.0  # Default values
    
    def _predict_tensorflow(self, features: np.ndarray) -> tuple:
        """Perform inference using regular TensorFlow"""
        try:
            start_time = time.perf_counter()
            
            result = self.model_manager.predict(features)
            
            inference_time = (time.perf_counter() - start_time) * 1000  # ms
            
            return result['class_id'], result['confidence'], inference_time
            
        except Exception as e:
            logging.error(f"TensorFlow inference error: {e}")
            return 0, 0.5, 100.0
    
    async def _process_audio_chunk(self, chunk: ProcessedAudioChunk):
        """Process audio chunk and perform inference"""
        try:
            # Perform inference
            if self.use_tflite:
                predicted_class, confidence, inference_time = self._predict_tflite(chunk.features)
            else:
                predicted_class, confidence, inference_time = self._predict_tensorflow(chunk.features)
            
            # Track performance
            self.detection_count += 1
            self.total_latency += inference_time
            
            # Log performance metrics
            self.performance_tracker.track_inference(
                latency_ms=inference_time,
                confidence=confidence,
                is_anomaly=(predicted_class == 1)
            )
            
            # Check for anomaly detection
            is_anomaly = predicted_class == 1
            class_name = 'anomaly' if is_anomaly else 'normal'
            
            if is_anomaly:
                logging.warning(f"🚨 ANOMALY DETECTED: {class_name} (confidence: {confidence:.2%}, "
                              f"latency: {inference_time:.1f}ms)")
                
                # Create fused detection for distribution
                detection = FusedDetection(
                    detection_id=f"{self.node_id}_{chunk.timestamp.timestamp()}",
                    timestamp=chunk.timestamp,
                    location=tuple(self.config.get('location', [0.0, 0.0, 0.0])),
                    detection_type=class_name,
                    confidence=confidence,
                    threat_level='high' if confidence > 0.8 else 'medium',
                    contributing_sensors=[chunk.sensor_id],
                    sensor_data={'hydrophone': chunk},
                    fusion_method='single_sensor'
                )
                
                # Distribute detection
                await self.deployment_manager.distribute_detection(detection)
            else:
                logging.info(f"Normal detection: confidence {confidence:.2%}, latency {inference_time:.1f}ms")
            
            # Log performance summary every 50 detections
            if self.detection_count % 50 == 0:
                avg_latency = self.total_latency / self.detection_count
                logging.info(f"Performance Summary - Detections: {self.detection_count}, "
                           f"Avg Latency: {avg_latency:.1f}ms")
                
                # Check latency compliance
                if avg_latency > 100:
                    logging.warning(f"⚠️ Average latency exceeds 100ms target: {avg_latency:.1f}ms")
            
        except Exception as e:
            logging.error(f"Error processing audio chunk: {e}")
    
    async def _on_detection_distributed(self, detection: FusedDetection):
        """Handle detection from distributed network"""
        logging.info(f"Received detection from network: {detection.detection_id} "
                    f"({detection.threat_level} threat)")
    
    async def start(self):
        """Start edge node operation"""
        try:
            logging.info(f"Starting edge node {self.node_id}...")
            
            # Start distributed deployment
            await self.deployment_manager.start()
            
            # Start data pipeline
            await self.data_pipeline.start()
            
            logging.info(f"✅ Edge node {self.node_id} is operational")
            logging.info(f"Model: {self.model_path}")
            logging.info(f"Stream: {self.stream_source}")
            logging.info(f"Location: {self.config.get('location', 'Unknown')}")
            
        except Exception as e:
            logging.error(f"Error starting edge node: {e}")
            raise
    
    async def stop(self):
        """Stop edge node operation"""
        try:
            logging.info(f"Stopping edge node {self.node_id}...")
            
            if self.data_pipeline:
                await self.data_pipeline.stop()
            
            if self.deployment_manager:
                await self.deployment_manager.stop()
            
            if self.performance_tracker:
                self.performance_tracker.stop()
            
            # Print final statistics
            if self.detection_count > 0:
                avg_latency = self.total_latency / self.detection_count
                stats = self.performance_tracker.get_stats()
                
                logging.info("📊 Final Performance Statistics:")
                logging.info(f"  Total Detections: {self.detection_count}")
                logging.info(f"  Average Latency: {avg_latency:.1f}ms")
                logging.info(f"  Latency Compliance: {stats.get('latency_compliance_rate', 0):.1%}")
                
                if 'anomaly_detection' in stats:
                    anomaly_stats = stats['anomaly_detection']
                    logging.info(f"  Anomalies Detected: {anomaly_stats.get('anomaly_count', 0)}")
                    logging.info(f"  Anomaly Rate: {anomaly_stats.get('anomaly_rate', 0):.1%}")
            
            logging.info(f"Edge node {self.node_id} stopped")
            
        except Exception as e:
            logging.error(f"Error stopping edge node: {e}")
    
    def get_status(self) -> dict:
        """Get current node status"""
        status = {
            'node_id': self.node_id,
            'model_path': self.model_path,
            'stream_source': self.stream_source,
            'use_tflite': self.use_tflite,
            'detection_count': self.detection_count,
            'running': self.data_pipeline is not None and self.data_pipeline.running if self.data_pipeline else False
        }
        
        if self.detection_count > 0:
            status['avg_latency_ms'] = self.total_latency / self.detection_count
        
        if self.performance_tracker:
            status['performance_stats'] = self.performance_tracker.get_stats()
        
        if self.deployment_manager:
            status['network_status'] = self.deployment_manager.get_system_status()
        
        return status


async def main():
    """Main entry point for edge node"""
    parser = argparse.ArgumentParser(description="Edge Node for Buoy Hydrophone Deployment")
    
    parser.add_argument('--model', required=True, 
                       help='Path to TensorFlow Lite or TensorFlow model')
    parser.add_argument('--stream', required=True,
                       help='Audio stream source (file path or "simulation")')
    parser.add_argument('--node-id', 
                       help='Unique node identifier')
    parser.add_argument('--location', nargs=3, type=float,
                       default=[40.7128, -74.0060, -10.0],
                       help='Node location: latitude longitude depth')
    parser.add_argument('--port', type=int, default=8080,
                       help='WebSocket port for node communication')
    parser.add_argument('--connect-to', nargs=2, action='append',
                       metavar=('IP', 'PORT'),
                       help='Connect to other nodes (can be used multiple times)')
    parser.add_argument('--cloud-sync', action='store_true',
                       help='Enable cloud synchronization')
    parser.add_argument('--cloud-endpoint', 
                       help='Cloud API endpoint')
    parser.add_argument('--api-key',
                       help='Cloud API key')
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       default='INFO',
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(f'edge_node_{args.node_id or "default"}.log')
        ]
    )
    
    # Validate model file
    if not Path(args.model).exists():
        logging.error(f"Model file not found: {args.model}")
        return 1
    
    # Validate stream source
    if args.stream != 'simulation' and not Path(args.stream).exists():
        logging.error(f"Stream file not found: {args.stream}")
        return 1
    
    # Create configuration
    config = {
        'node_id': args.node_id or f"buoy_{int(time.time())}",
        'model_path': args.model,
        'stream_source': args.stream,
        'location': args.location,
        'port': args.port,
        'cloud_sync': args.cloud_sync,
        'cloud_endpoint': args.cloud_endpoint or '',
        'api_key': args.api_key or '',
        'connect_to_nodes': []
    }
    
    # Add connection targets
    if args.connect_to:
        for ip, port in args.connect_to:
            config['connect_to_nodes'].append({
                'ip': ip,
                'port': int(port)
            })
    
    # Create and run edge node
    edge_node = EdgeNode(config)
    
    try:
        await edge_node.initialize()
        await edge_node.start()
        
        # Run until interrupted
        logging.info("Edge node running. Press Ctrl+C to stop.")
        while True:
            await asyncio.sleep(10)
            
            # Print status every 60 seconds
            status = edge_node.get_status()
            if status['detection_count'] > 0:
                logging.info(f"Status: {status['detection_count']} detections, "
                           f"avg latency: {status.get('avg_latency_ms', 0):.1f}ms")
            
    except KeyboardInterrupt:
        logging.info("Received interrupt signal")
    except Exception as e:
        logging.error(f"Edge node error: {e}")
        return 1
    finally:
        await edge_node.stop()
    
    return 0


if __name__ == "__main__":
    try:
        exit_code = asyncio.run(main())
        sys.exit(exit_code)
    except KeyboardInterrupt:
        logging.info("Edge node terminated by user")
        sys.exit(0)
    except Exception as e:
        logging.error(f"Fatal error: {e}")
        sys.exit(1)