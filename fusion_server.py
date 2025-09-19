#!/usr/bin/env python3
"""
Central Fusion Server for Multi-Sensor Maritime Security

This script runs the central fusion server that coordinates multiple sensor inputs
and provides comprehensive threat intelligence for maritime security operations.

Usage:
    python fusion_server.py --config config/multisensor.yaml
"""

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path
import yaml
from datetime import datetime, timedelta

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from sensor_fusion import create_multi_sensor_system, FusedDetection
from threat_intelligence import create_threat_intelligence_manager
from explainable_ai import create_explainability_manager
from distributed_deployment import create_distributed_deployment_manager
from monitor import create_performance_tracker
from utils import ConfigManager


class FusionServer:
    """Central fusion server for maritime security operations"""
    
    def __init__(self, config: dict):
        self.config = config
        self.server_id = config.get('server_id', f"fusion_server_{int(time.time())}")
        
        # Core components
        self.multi_sensor_system = None
        self.threat_intelligence = None
        self.explainable_ai = None
        self.deployment_manager = None
        self.performance_tracker = None
        
        # Statistics
        self.fusion_count = 0
        self.threat_count = 0
        self.start_time = datetime.now()
        
        logging.info(f"FusionServer {self.server_id} initialized")
    
    async def initialize(self):
        """Initialize fusion server components"""
        try:
            logging.info("Initializing fusion server...")
            
            # Initialize multi-sensor fusion system
            sensor_config = self.config.get('sensors', {})
            self.multi_sensor_system = create_multi_sensor_system(sensor_config)
            self.multi_sensor_system.add_fusion_callback(self._on_fused_detection)
            
            # Initialize threat intelligence
            threat_config = self.config.get('threat_intelligence', {})
            self.threat_intelligence = create_threat_intelligence_manager(threat_config)
            
            # Initialize explainable AI (if model provided)
            explainable_config = self.config.get('explainable_ai', {})
            if explainable_config.get('enabled', False):
                # Would need a model instance for explainable AI
                logging.info("Explainable AI configured (requires model integration)")
            
            # Initialize distributed deployment
            deployment_config = self.config.get('deployment', {})
            deployment_config['node'] = {
                'node_id': self.server_id,
                'node_type': 'fusion_server',
                'location': self.config.get('location', [40.7128, -74.0060, 0.0]),
                'ip_address': deployment_config.get('ip_address', '0.0.0.0'),
                'port': deployment_config.get('port', 8081),
                'capabilities': ['fusion', 'threat_intelligence', 'coordination']
            }
            
            self.deployment_manager = create_distributed_deployment_manager(deployment_config)
            self.deployment_manager.add_detection_callback(self._on_detection_from_network)
            self.deployment_manager.add_threat_callback(self._on_threat_from_network)
            
            # Initialize performance tracking
            perf_config = self.config.get('performance', {})
            self.performance_tracker = create_performance_tracker(perf_config)
            self.performance_tracker.start()
            
            logging.info("Fusion server initialization complete")
            
        except Exception as e:
            logging.error(f"Error initializing fusion server: {e}")
            raise
    
    async def _on_fused_detection(self, detection: FusedDetection):
        """Handle fused detection from multi-sensor system"""
        try:
            self.fusion_count += 1
            
            logging.info(f"🔍 Fused Detection #{self.fusion_count}: {detection.detection_type} "
                        f"(confidence: {detection.confidence:.2%}, threat: {detection.threat_level})")
            logging.info(f"  Location: {detection.location}")
            logging.info(f"  Sensors: {', '.join(detection.contributing_sensors)}")
            logging.info(f"  Method: {detection.fusion_method}")
            
            # Process through threat intelligence
            threat = self.threat_intelligence.process_detection(detection)
            if threat:
                self.threat_count += 1
                logging.warning(f"⚠️ Threat Intelligence #{self.threat_count}: {threat.threat_type} "
                              f"(severity: {threat.severity})")
                
                # Distribute threat intelligence
                await self.deployment_manager.distribute_threat(threat)
            
            # Distribute fused detection
            await self.deployment_manager.distribute_detection(detection)
            
            # Get risk assessment for detection location
            risk_assessment = self.threat_intelligence.get_current_risk_assessment(detection.location)
            if risk_assessment.risk_level in ['high', 'very_high']:
                logging.warning(f"🚨 HIGH RISK AREA: {risk_assessment.risk_level} "
                              f"(score: {risk_assessment.risk_score:.2f})")
                logging.warning(f"  Recommendations: {', '.join(risk_assessment.recommendations)}")
            
        except Exception as e:
            logging.error(f"Error processing fused detection: {e}")
    
    async def _on_detection_from_network(self, detection: FusedDetection):
        """Handle detection received from network nodes"""
        logging.info(f"📡 Network Detection: {detection.detection_id} from network")
        
        # Could add additional processing or correlation here
        
    async def _on_threat_from_network(self, threat_data: dict):
        """Handle threat intelligence from network nodes"""
        logging.info(f"🌐 Network Threat: {threat_data.get('threat_id', 'unknown')} from network")
    
    async def start(self):
        """Start fusion server operation"""
        try:
            logging.info(f"Starting fusion server {self.server_id}...")
            
            # Start distributed deployment
            await self.deployment_manager.start()
            
            # Start multi-sensor system
            await self.multi_sensor_system.start_all_sensors()
            
            # Start periodic reporting
            asyncio.create_task(self._periodic_reporting())
            
            logging.info(f"✅ Fusion server {self.server_id} is operational")
            logging.info("🌊 Maritime Security Fusion Server Ready")
            logging.info("=" * 50)
            
        except Exception as e:
            logging.error(f"Error starting fusion server: {e}")
            raise
    
    async def stop(self):
        """Stop fusion server operation"""
        try:
            logging.info(f"Stopping fusion server {self.server_id}...")
            
            if self.multi_sensor_system:
                await self.multi_sensor_system.stop_all_sensors()
            
            if self.deployment_manager:
                await self.deployment_manager.stop()
            
            if self.performance_tracker:
                self.performance_tracker.stop()
            
            # Print final statistics
            self._print_final_statistics()
            
            logging.info(f"Fusion server {self.server_id} stopped")
            
        except Exception as e:
            logging.error(f"Error stopping fusion server: {e}")
    
    async def _periodic_reporting(self):
        """Periodic status reporting"""
        while True:
            try:
                await asyncio.sleep(300)  # Report every 5 minutes
                
                uptime = datetime.now() - self.start_time
                
                logging.info("📊 Fusion Server Status Report")
                logging.info(f"  Uptime: {uptime}")
                logging.info(f"  Fused Detections: {self.fusion_count}")
                logging.info(f"  Threats Identified: {self.threat_count}")
                
                # Get sensor status
                sensor_status = self.multi_sensor_system.get_sensor_status()
                logging.info(f"  Connected Sensors: Hydrophones={sensor_status['hydrophones']['count']}, "
                           f"Sonar={sensor_status['sonar']['count']}, AIS={sensor_status['ais']['count']}")
                
                # Get network status
                network_status = self.deployment_manager.get_system_status()
                logging.info(f"  Network Nodes: {network_status['network_status']['online_nodes']} online")
                
                # Get threat summary
                threat_summary = self.threat_intelligence.get_threat_summary(hours_back=1)
                logging.info(f"  Recent Threats (1h): {threat_summary.get('total_threats', 0)}")
                
                logging.info("=" * 50)
                
            except Exception as e:
                logging.error(f"Error in periodic reporting: {e}")
    
    def _print_final_statistics(self):
        """Print final statistics"""
        uptime = datetime.now() - self.start_time
        
        logging.info("📈 Final Fusion Server Statistics:")
        logging.info(f"  Total Uptime: {uptime}")
        logging.info(f"  Total Fused Detections: {self.fusion_count}")
        logging.info(f"  Total Threats Identified: {self.threat_count}")
        
        if self.fusion_count > 0:
            detection_rate = self.fusion_count / uptime.total_seconds() * 3600  # per hour
            logging.info(f"  Detection Rate: {detection_rate:.1f} detections/hour")
        
        if self.threat_count > 0:
            threat_rate = self.threat_count / self.fusion_count
            logging.info(f"  Threat Rate: {threat_rate:.1%} of detections")
        
        # Get threat intelligence summary
        threat_summary = self.threat_intelligence.get_threat_summary(hours_back=24)
        if threat_summary:
            logging.info("  Threat Summary (24h):")
            for severity, count in threat_summary.get('by_severity', {}).items():
                logging.info(f"    {severity}: {count}")
    
    def get_status(self) -> dict:
        """Get current server status"""
        uptime = datetime.now() - self.start_time
        
        status = {
            'server_id': self.server_id,
            'uptime_seconds': uptime.total_seconds(),
            'fusion_count': self.fusion_count,
            'threat_count': self.threat_count,
            'running': True
        }
        
        if self.multi_sensor_system:
            status['sensor_status'] = self.multi_sensor_system.get_sensor_status()
        
        if self.deployment_manager:
            status['network_status'] = self.deployment_manager.get_system_status()
        
        if self.threat_intelligence:
            status['threat_summary'] = self.threat_intelligence.get_threat_summary()
        
        return status


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    config_file = Path(config_path)
    
    if not config_file.exists():
        # Create default configuration
        default_config = {
            'server_id': 'central_fusion_server',
            'location': [40.7128, -74.0060, 0.0],  # New York Harbor
            
            'sensors': {
                'fusion': {
                    'fusion_window_seconds': 10.0,
                    'confidence_threshold': 0.6,
                    'spatial_correlation_radius_m': 1000.0,
                    'fusion_algorithm': 'spatial_temporal'
                },
                'sonar': [
                    {
                        'sensor_id': 'sonar_001',
                        'location': [40.7128, -74.0060, -50.0],
                        'max_range_m': 5000,
                        'frequency_khz': 200
                    }
                ],
                'ais': [
                    {
                        'sensor_id': 'ais_001',
                        'location': [40.7128, -74.0060, 0.0],
                        'coverage_radius_km': 50
                    }
                ]
            },
            
            'threat_intelligence': {
                'database_path': 'threat_intelligence.db',
                'pattern_update_hours': 6
            },
            
            'explainable_ai': {
                'enabled': False,
                'methods': ['gradcam', 'shap']
            },
            
            'deployment': {
                'ip_address': '0.0.0.0',
                'port': 8081,
                'cloud': {
                    'sync_enabled': False,
                    'sync_interval_minutes': 15
                }
            },
            
            'performance': {
                'target_latency_ms': 100,
                'track_system_resources': True,
                'monitor_interval_seconds': 1.0
            }
        }
        
        # Save default configuration
        config_file.parent.mkdir(parents=True, exist_ok=True)
        with open(config_file, 'w') as f:
            yaml.dump(default_config, f, default_flow_style=False, indent=2)
        
        logging.info(f"Created default configuration: {config_path}")
        return default_config
    
    else:
        # Load existing configuration
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
        
        logging.info(f"Loaded configuration: {config_path}")
        return config


async def main():
    """Main entry point for fusion server"""
    parser = argparse.ArgumentParser(description="Central Fusion Server for Maritime Security")
    
    parser.add_argument('--config', required=True,
                       help='Configuration file path (YAML)')
    parser.add_argument('--server-id',
                       help='Override server ID from config')
    parser.add_argument('--port', type=int,
                       help='Override port from config')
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
            logging.FileHandler('fusion_server.log')
        ]
    )
    
    # Load configuration
    try:
        config = load_config(args.config)
    except Exception as e:
        logging.error(f"Error loading configuration: {e}")
        return 1
    
    # Apply command line overrides
    if args.server_id:
        config['server_id'] = args.server_id
    
    if args.port:
        config['deployment']['port'] = args.port
    
    # Create and run fusion server
    fusion_server = FusionServer(config)
    
    try:
        await fusion_server.initialize()
        await fusion_server.start()
        
        # Run until interrupted
        logging.info("Fusion server running. Press Ctrl+C to stop.")
        while True:
            await asyncio.sleep(60)  # Heartbeat every minute
            
    except KeyboardInterrupt:
        logging.info("Received interrupt signal")
    except Exception as e:
        logging.error(f"Fusion server error: {e}")
        return 1
    finally:
        await fusion_server.stop()
    
    return 0


if __name__ == "__main__":
    try:
        exit_code = asyncio.run(main())
        sys.exit(exit_code)
    except KeyboardInterrupt:
        logging.info("Fusion server terminated by user")
        sys.exit(0)
    except Exception as e:
        logging.error(f"Fatal error: {e}")
        sys.exit(1)