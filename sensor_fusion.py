"""
Multi-Sensor Data Fusion for Maritime Security Platform

This module integrates hydrophones, sonar, and AIS feeds for comprehensive
underwater domain awareness and threat detection with data fusion capabilities.
"""

import asyncio
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
import json

from data_pipeline import ProcessedAudioChunk


@dataclass
class SensorReading:
    """Base sensor reading data structure"""
    sensor_id: str
    sensor_type: str
    timestamp: datetime
    location: Tuple[float, float, float]  # lat, lon, depth
    data: Any
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SonarReading(SensorReading):
    """Sonar sensor reading with range and bearing"""
    range_m: float = 0.0
    bearing_deg: float = 0.0
    target_strength_db: float = 0.0
    
    def __post_init__(self):
        self.sensor_type = 'sonar'


@dataclass
class AISReading(SensorReading):
    """AIS vessel reading"""
    vessel_id: str = ""
    vessel_name: str = ""
    speed_knots: float = 0.0
    course_deg: float = 0.0
    
    def __post_init__(self):
        self.sensor_type = 'ais'


@dataclass
class FusedDetection:
    """Multi-sensor fused detection result"""
    detection_id: str
    timestamp: datetime
    location: Tuple[float, float, float]
    detection_type: str
    confidence: float
    threat_level: str  # 'low', 'medium', 'high', 'critical'
    contributing_sensors: List[str]
    sensor_data: Dict[str, SensorReading]
    fusion_method: str


class SonarInterface:
    """Interface for sonar systems"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.sensor_id = config['sensor_id']
        self.location = tuple(config.get('location', [0.0, 0.0, 0.0]))
        self.connected = False
        self.max_range_m = config.get('max_range_m', 5000)
    
    async def connect(self) -> bool:
        """Connect to sonar system"""
        await asyncio.sleep(0.1)  # Simulate connection
        self.connected = True
        logging.info(f"Connected to sonar {self.sensor_id}")
        return True
    
    async def get_sonar_data(self) -> Optional[SonarReading]:
        """Get sonar detection data"""
        if not self.connected or np.random.random() > 0.3:
            return None
        
        range_m = np.random.uniform(100, self.max_range_m)
        bearing_deg = np.random.uniform(0, 360)
        target_strength = np.random.uniform(-60, -20)
        
        # Calculate target location
        lat_offset = (range_m * np.cos(np.radians(bearing_deg))) / 111000
        lon_offset = (range_m * np.sin(np.radians(bearing_deg))) / 111000
        
        target_location = (
            self.location[0] + lat_offset,
            self.location[1] + lon_offset,
            -range_m * 0.1
        )
        
        return SonarReading(
            sensor_id=self.sensor_id,
            timestamp=datetime.now(),
            location=target_location,
            data={'echo_strength': target_strength},
            range_m=range_m,
            bearing_deg=bearing_deg,
            target_strength_db=target_strength,
            confidence=min(1.0, abs(target_strength) / 60.0)
        )


class AISInterface:
    """Interface for AIS data feeds"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.sensor_id = config['sensor_id']
        self.location = tuple(config.get('location', [0.0, 0.0, 0.0]))
        self.connected = False
    
    async def connect(self) -> bool:
        """Connect to AIS data feed"""
        await asyncio.sleep(0.1)
        self.connected = True
        logging.info(f"Connected to AIS feed {self.sensor_id}")
        return True
    
    async def get_ais_data(self) -> Optional[AISReading]:
        """Get AIS vessel data"""
        if not self.connected or np.random.random() > 0.2:
            return None
        
        # Generate simulated vessel data
        lat_offset = np.random.uniform(-0.5, 0.5)
        lon_offset = np.random.uniform(-0.5, 0.5)
        
        vessel_types = ['Cargo', 'Tanker', 'Fishing', 'Military', 'Unknown']
        
        return AISReading(
            sensor_id=self.sensor_id,
            timestamp=datetime.now(),
            location=(
                self.location[0] + lat_offset,
                self.location[1] + lon_offset,
                0.0
            ),
            data={'simulated': True},
            vessel_id=f"V{np.random.randint(100000, 999999)}",
            vessel_name=f"Vessel_{np.random.randint(1, 1000)}",
            speed_knots=np.random.uniform(0, 25),
            course_deg=np.random.uniform(0, 360),
            confidence=0.9
        )


class MultiSensorFusion:
    """Multi-sensor data fusion engine"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.fusion_window_seconds = config.get('fusion_window_seconds', 10.0)
        self.spatial_radius_m = config.get('spatial_correlation_radius_m', 1000.0)
        
        # Data buffers
        self.hydrophone_buffer: List[ProcessedAudioChunk] = []
        self.sonar_buffer: List[SonarReading] = []
        self.ais_buffer: List[AISReading] = []
        
        self.fused_detections: List[FusedDetection] = []
        self.detection_callbacks: List[callable] = []
    
    def add_detection_callback(self, callback: callable):
        """Add callback for fused detections"""
        self.detection_callbacks.append(callback)
    
    def add_hydrophone_data(self, chunk: ProcessedAudioChunk):
        """Add hydrophone data and attempt fusion"""
        self.hydrophone_buffer.append(chunk)
        self._cleanup_buffers()
        self._attempt_fusion()
    
    def add_sonar_data(self, reading: SonarReading):
        """Add sonar data and attempt fusion"""
        self.sonar_buffer.append(reading)
        self._cleanup_buffers()
        self._attempt_fusion()
    
    def add_ais_data(self, reading: AISReading):
        """Add AIS data and attempt fusion"""
        self.ais_buffer.append(reading)
        self._cleanup_buffers()
        self._attempt_fusion()
    
    def _cleanup_buffers(self):
        """Remove old data from buffers"""
        cutoff = datetime.now() - timedelta(seconds=self.fusion_window_seconds * 2)
        self.hydrophone_buffer = [d for d in self.hydrophone_buffer if d.timestamp >= cutoff]
        self.sonar_buffer = [d for d in self.sonar_buffer if d.timestamp >= cutoff]
        self.ais_buffer = [d for d in self.ais_buffer if d.timestamp >= cutoff]
    
    def _attempt_fusion(self):
        """Attempt to create fused detections"""
        current_time = datetime.now()
        window_start = current_time - timedelta(seconds=self.fusion_window_seconds)
        
        # Get recent anomalous hydrophone data
        recent_anomalies = []
        for chunk in self.hydrophone_buffer:
            if (chunk.timestamp >= window_start and 
                hasattr(chunk, 'is_anomaly') and 
                getattr(chunk, 'is_anomaly', False)):
                recent_anomalies.append(chunk)
        
        # Find correlated sensor data and create fused detections
        for anomaly in recent_anomalies:
            correlated_sonar = self._find_correlations(anomaly, self.sonar_buffer)
            correlated_ais = self._find_correlations(anomaly, self.ais_buffer)
            
            if correlated_sonar or correlated_ais:
                detection = self._create_fused_detection(anomaly, correlated_sonar, correlated_ais)
                self.fused_detections.append(detection)
                
                # Trigger callbacks
                for callback in self.detection_callbacks:
                    try:
                        callback(detection)
                    except Exception as e:
                        logging.error(f"Error in fusion callback: {e}")
    
    def _find_correlations(self, reference, sensor_data_list) -> List:
        """Find spatially and temporally correlated sensor data"""
        correlations = []
        ref_location = getattr(reference, 'location', (0.0, 0.0, 0.0))
        ref_time = reference.timestamp
        
        for data in sensor_data_list:
            # Check spatial correlation
            distance = self._calculate_distance(ref_location, data.location)
            if distance <= self.spatial_radius_m:
                # Check temporal correlation (within 30 seconds)
                time_diff = abs((data.timestamp - ref_time).total_seconds())
                if time_diff <= 30.0:
                    correlations.append(data)
        
        return correlations
    
    def _calculate_distance(self, loc1: Tuple, loc2: Tuple) -> float:
        """Calculate distance between locations"""
        lat_diff = (loc1[0] - loc2[0]) * 111000
        lon_diff = (loc1[1] - loc2[1]) * 111000
        return np.sqrt(lat_diff**2 + lon_diff**2)
    
    def _create_fused_detection(self, hydrophone_data, sonar_data, ais_data) -> FusedDetection:
        """Create fused detection from correlated sensor data"""
        # Calculate threat indicators
        threat_score = 0.4  # Base score for acoustic anomaly
        
        if sonar_data:
            threat_score += 0.2  # Sonar contact
        
        unknown_vessels = [ais for ais in ais_data if 'Unknown' in getattr(ais, 'vessel_name', '')]
        if unknown_vessels:
            threat_score += 0.15
        
        high_speed_vessels = [ais for ais in ais_data if getattr(ais, 'speed_knots', 0) > 30]
        if high_speed_vessels:
            threat_score += 0.1
        
        # No AIS but sonar contact (stealth vessel)
        if sonar_data and not ais_data:
            threat_score += 0.15
        
        # Determine threat level
        if threat_score >= 0.9:
            threat_level = 'critical'
        elif threat_score >= 0.7:
            threat_level = 'high'
        elif threat_score >= 0.5:
            threat_level = 'medium'
        else:
            threat_level = 'low'
        
        # Collect contributing sensors and data
        contributing_sensors = [hydrophone_data.sensor_id]
        sensor_data = {'hydrophone': hydrophone_data}
        
        for sonar in sonar_data:
            contributing_sensors.append(sonar.sensor_id)
            sensor_data[f'sonar_{sonar.sensor_id}'] = sonar
        
        for ais in ais_data:
            contributing_sensors.append(ais.sensor_id)
            sensor_data[f'ais_{ais.sensor_id}'] = ais
        
        return FusedDetection(
            detection_id=f"fusion_{datetime.now().timestamp()}",
            timestamp=hydrophone_data.timestamp,
            location=getattr(hydrophone_data, 'location', (0.0, 0.0, 0.0)),
            detection_type='anomaly',
            confidence=threat_score,
            threat_level=threat_level,
            contributing_sensors=contributing_sensors,
            sensor_data=sensor_data,
            fusion_method='spatial_temporal'
        )
    
    def get_recent_detections(self, minutes: int = 30) -> List[FusedDetection]:
        """Get recent fused detections"""
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        return [d for d in self.fused_detections if d.timestamp >= cutoff_time]


class MultiSensorManager:
    """Manager for coordinating multiple sensor types"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.sonar_interfaces = {}
        self.ais_interfaces = {}
        self.fusion_engine = MultiSensorFusion(config.get('fusion', {}))
        self.running = False
    
    def add_sonar(self, interface: SonarInterface):
        """Add sonar interface"""
        self.sonar_interfaces[interface.sensor_id] = interface
    
    def add_ais(self, interface: AISInterface):
        """Add AIS interface"""
        self.ais_interfaces[interface.sensor_id] = interface
    
    def add_fusion_callback(self, callback: callable):
        """Add callback for fused detections"""
        self.fusion_engine.add_detection_callback(callback)
    
    async def start_all_sensors(self):
        """Start all sensor interfaces"""
        self.running = True
        
        # Connect all sensors
        for interface in self.sonar_interfaces.values():
            await interface.connect()
        
        for interface in self.ais_interfaces.values():
            await interface.connect()
        
        # Start data collection
        asyncio.create_task(self._data_collection_worker())
        logging.info("Multi-sensor system started")
    
    async def _data_collection_worker(self):
        """Background worker for sensor data collection"""
        while self.running:
            # Collect sonar data
            for interface in self.sonar_interfaces.values():
                try:
                    reading = await interface.get_sonar_data()
                    if reading:
                        self.fusion_engine.add_sonar_data(reading)
                except Exception as e:
                    logging.error(f"Error collecting sonar data: {e}")
            
            # Collect AIS data
            for interface in self.ais_interfaces.values():
                try:
                    reading = await interface.get_ais_data()
                    if reading:
                        self.fusion_engine.add_ais_data(reading)
                except Exception as e:
                    logging.error(f"Error collecting AIS data: {e}")
            
            await asyncio.sleep(1.0)  # Collection interval
    
    def get_sensor_status(self) -> Dict[str, Any]:
        """Get status of all sensors"""
        return {
            'sonar_count': len(self.sonar_interfaces),
            'ais_count': len(self.ais_interfaces),
            'recent_detections': len(self.fusion_engine.get_recent_detections()),
            'running': self.running
        }


def create_multi_sensor_system(config: Dict[str, Any]) -> MultiSensorManager:
    """Create multi-sensor system from configuration"""
    manager = MultiSensorManager(config)
    
    # Add sensors from config
    sensors_config = config.get('sensors', {})
    
    for sonar_config in sensors_config.get('sonar', []):
        sonar = SonarInterface(sonar_config)
        manager.add_sonar(sonar)
    
    for ais_config in sensors_config.get('ais', []):
        ais = AISInterface(ais_config)
        manager.add_ais(ais)
    
    return manager