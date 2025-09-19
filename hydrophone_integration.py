"""
Modular Architecture for Real Hydrophone Integration
and Scalable Underwater Acoustic Detection System

This module provides a comprehensive modular architecture that enables
easy integration with real hydrophone sensors, supports various data
streaming protocols, and ensures scalability for production deployments.
"""

import asyncio
import socket
import struct
import threading
import queue
import numpy as np
import yaml
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Callable, Any, Tuple, Union
from dataclasses import dataclass, field
from datetime import datetime
import serial
import websockets
import json
from pathlib import Path
import logging

# Network and protocol imports
try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False


@dataclass
class SensorConfiguration:
    """Configuration for hydrophone sensors"""
    sensor_id: str
    sensor_type: str  # 'analog', 'digital', 'network', 'simulation'
    sample_rate: int
    bit_depth: int
    channels: int
    calibration_factor: float = 1.0
    frequency_response: Optional[Dict[str, float]] = None
    location: Optional[Tuple[float, float, float]] = None  # lat, lon, depth
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AudioChunk:
    """Standardized audio data chunk"""
    sensor_id: str
    timestamp: datetime
    sample_rate: int
    channels: int
    data: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)


class HydrophoneInterface(ABC):
    """Abstract interface for hydrophone sensors"""
    
    @abstractmethod
    async def connect(self) -> bool:
        """Connect to the hydrophone sensor"""
        pass
    
    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect from the hydrophone sensor"""
        pass
    
    @abstractmethod
    async def read_audio_chunk(self) -> Optional[AudioChunk]:
        """Read an audio chunk from the sensor"""
        pass
    
    @abstractmethod
    def get_configuration(self) -> SensorConfiguration:
        """Get sensor configuration"""
        pass
    
    @abstractmethod
    async def calibrate(self) -> bool:
        """Perform sensor calibration"""
        pass


class AnalogHydrophone(HydrophoneInterface):
    """Interface for analog hydrophone sensors via ADC"""
    
    def __init__(self, config: SensorConfiguration, adc_device: str = "/dev/spidev0.0"):
        self.config = config
        self.adc_device = adc_device
        self.connected = False
        self.calibration_data = None
        
    async def connect(self) -> bool:
        """Connect to analog hydrophone via ADC"""
        try:
            # Initialize ADC connection (placeholder for actual ADC library)
            # In real implementation, use libraries like spidev for Raspberry Pi
            self.connected = True
            logging.info(f"Connected to analog hydrophone {self.config.sensor_id}")
            return True
        except Exception as e:
            logging.error(f"Failed to connect to analog hydrophone: {e}")
            return False
    
    async def disconnect(self) -> None:
        """Disconnect from ADC"""
        self.connected = False
        logging.info(f"Disconnected from analog hydrophone {self.config.sensor_id}")
    
    async def read_audio_chunk(self) -> Optional[AudioChunk]:
        """Read audio data from ADC"""
        if not self.connected:
            return None
        
        try:
            # Simulate ADC reading (replace with actual ADC code)
            chunk_size = int(self.config.sample_rate * 0.1)  # 100ms chunks
            raw_data = np.random.randint(-32768, 32767, chunk_size, dtype=np.int16)
            
            # Apply calibration
            if self.calibration_data:
                raw_data = raw_data * self.config.calibration_factor
            
            return AudioChunk(
                sensor_id=self.config.sensor_id,
                timestamp=datetime.now(),
                sample_rate=self.config.sample_rate,
                channels=self.config.channels,
                data=raw_data,
                metadata={'source': 'analog_adc'}
            )
        except Exception as e:
            logging.error(f"Error reading from analog hydrophone: {e}")
            return None
    
    def get_configuration(self) -> SensorConfiguration:
        return self.config
    
    async def calibrate(self) -> bool:
        """Perform analog sensor calibration"""
        try:
            # Implement calibration routine
            logging.info(f"Calibrating analog hydrophone {self.config.sensor_id}")
            await asyncio.sleep(1)  # Simulate calibration time
            self.calibration_data = {'gain': 1.0, 'offset': 0.0}
            return True
        except Exception as e:
            logging.error(f"Calibration failed: {e}")
            return False


class DigitalHydrophone(HydrophoneInterface):
    """Interface for digital hydrophone sensors via serial/USB"""
    
    def __init__(self, config: SensorConfiguration, port: str, baudrate: int = 115200):
        self.config = config
        self.port = port
        self.baudrate = baudrate
        self.serial_connection = None
        self.connected = False
    
    async def connect(self) -> bool:
        """Connect to digital hydrophone via serial"""
        try:
            self.serial_connection = serial.Serial(
                self.port, 
                self.baudrate, 
                timeout=1.0
            )
            self.connected = True
            logging.info(f"Connected to digital hydrophone {self.config.sensor_id} on {self.port}")
            return True
        except Exception as e:
            logging.error(f"Failed to connect to digital hydrophone: {e}")
            return False
    
    async def disconnect(self) -> None:
        """Disconnect from serial port"""
        if self.serial_connection:
            self.serial_connection.close()
        self.connected = False
        logging.info(f"Disconnected from digital hydrophone {self.config.sensor_id}")
    
    async def read_audio_chunk(self) -> Optional[AudioChunk]:
        """Read audio data from serial connection"""
        if not self.connected or not self.serial_connection:
            return None
        
        try:
            # Read header (timestamp + metadata)
            header = self.serial_connection.read(16)  # 16 bytes header
            if len(header) < 16:
                return None
            
            # Parse header
            timestamp_ms, chunk_size = struct.unpack('<QI', header[:12])
            timestamp = datetime.fromtimestamp(timestamp_ms / 1000.0)
            
            # Read audio data
            data_bytes = self.serial_connection.read(chunk_size * 2)  # 16-bit samples
            if len(data_bytes) < chunk_size * 2:
                return None
            
            # Convert to numpy array
            audio_data = np.frombuffer(data_bytes, dtype=np.int16)
            
            return AudioChunk(
                sensor_id=self.config.sensor_id,
                timestamp=timestamp,
                sample_rate=self.config.sample_rate,
                channels=self.config.channels,
                data=audio_data,
                metadata={'source': 'digital_serial'}
            )
        except Exception as e:
            logging.error(f"Error reading from digital hydrophone: {e}")
            return None
    
    def get_configuration(self) -> SensorConfiguration:
        return self.config
    
    async def calibrate(self) -> bool:
        """Perform digital sensor calibration"""
        try:
            if not self.connected:
                return False
            
            # Send calibration command
            calibration_cmd = b'CAL\n'
            self.serial_connection.write(calibration_cmd)
            
            # Wait for response
            response = self.serial_connection.readline()
            if b'OK' in response:
                logging.info(f"Digital hydrophone {self.config.sensor_id} calibrated successfully")
                return True
            else:
                logging.error(f"Calibration failed for {self.config.sensor_id}")
                return False
        except Exception as e:
            logging.error(f"Calibration error: {e}")
            return False


class NetworkHydrophone(HydrophoneInterface):
    """Interface for network-connected hydrophone sensors"""
    
    def __init__(self, config: SensorConfiguration, host: str, port: int, 
                 protocol: str = 'tcp'):
        self.config = config
        self.host = host
        self.port = port
        self.protocol = protocol.lower()
        self.socket = None
        self.connected = False
    
    async def connect(self) -> bool:
        """Connect to network hydrophone"""
        try:
            if self.protocol == 'tcp':
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.socket.connect((self.host, self.port))
            elif self.protocol == 'udp':
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self.socket.bind(('', self.port))
            
            self.connected = True
            logging.info(f"Connected to network hydrophone {self.config.sensor_id} at {self.host}:{self.port}")
            return True
        except Exception as e:
            logging.error(f"Failed to connect to network hydrophone: {e}")
            return False
    
    async def disconnect(self) -> None:
        """Disconnect from network"""
        if self.socket:
            self.socket.close()
        self.connected = False
        logging.info(f"Disconnected from network hydrophone {self.config.sensor_id}")
    
    async def read_audio_chunk(self) -> Optional[AudioChunk]:
        """Read audio data from network"""
        if not self.connected or not self.socket:
            return None
        
        try:
            if self.protocol == 'tcp':
                # Read fixed-size header
                header_data = self._recv_exact(20)  # timestamp(8) + size(4) + channels(4) + rate(4)
                if not header_data:
                    return None
                
                timestamp_ms, data_size, channels, sample_rate = struct.unpack('<QIII', header_data)
                timestamp = datetime.fromtimestamp(timestamp_ms / 1000.0)
                
                # Read audio data
                audio_bytes = self._recv_exact(data_size)
                if not audio_bytes:
                    return None
                
                audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
                
            elif self.protocol == 'udp':
                # Receive UDP packet
                data, addr = self.socket.recvfrom(65536)
                if len(data) < 20:
                    return None
                
                # Parse header
                timestamp_ms, data_size, channels, sample_rate = struct.unpack('<QIII', data[:20])
                timestamp = datetime.fromtimestamp(timestamp_ms / 1000.0)
                
                # Extract audio data
                audio_data = np.frombuffer(data[20:20+data_size], dtype=np.int16)
            
            return AudioChunk(
                sensor_id=self.config.sensor_id,
                timestamp=timestamp,
                sample_rate=sample_rate,
                channels=channels,
                data=audio_data,
                metadata={'source': f'network_{self.protocol}', 'remote_addr': self.host}
            )
        except Exception as e:
            logging.error(f"Error reading from network hydrophone: {e}")
            return None
    
    def _recv_exact(self, size: int) -> Optional[bytes]:
        """Receive exact number of bytes from TCP socket"""
        data = b''
        while len(data) < size:
            chunk = self.socket.recv(size - len(data))
            if not chunk:
                return None
            data += chunk
        return data
    
    def get_configuration(self) -> SensorConfiguration:
        return self.config
    
    async def calibrate(self) -> bool:
        """Perform network sensor calibration"""
        try:
            if not self.connected:
                return False
            
            # Send calibration request
            calibration_msg = struct.pack('<I', 0xCAL1BAT3)  # Magic calibration command
            if self.protocol == 'tcp':
                self.socket.send(calibration_msg)
                response = self.socket.recv(4)
                return struct.unpack('<I', response)[0] == 0x0K
            
            return True
        except Exception as e:
            logging.error(f"Network calibration error: {e}")
            return False


class MQTTHydrophone(HydrophoneInterface):
    """Interface for MQTT-connected hydrophone sensors"""
    
    def __init__(self, config: SensorConfiguration, broker_host: str, 
                 broker_port: int = 1883, topic: str = "hydrophone/data"):
        if not MQTT_AVAILABLE:
            raise ImportError("paho-mqtt is required for MQTT hydrophone support")
        
        self.config = config
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.topic = topic
        self.client = None
        self.data_queue = queue.Queue()
        self.connected = False
    
    async def connect(self) -> bool:
        """Connect to MQTT broker"""
        try:
            self.client = mqtt.Client()
            self.client.on_connect = self._on_connect
            self.client.on_message = self._on_message
            
            self.client.connect(self.broker_host, self.broker_port, 60)
            self.client.loop_start()
            
            # Wait for connection
            await asyncio.sleep(1)
            self.connected = True
            logging.info(f"Connected to MQTT hydrophone {self.config.sensor_id}")
            return True
        except Exception as e:
            logging.error(f"Failed to connect to MQTT broker: {e}")
            return False
    
    async def disconnect(self) -> None:
        """Disconnect from MQTT broker"""
        if self.client:
            self.client.loop_stop()
            self.client.disconnect()
        self.connected = False
        logging.info(f"Disconnected from MQTT hydrophone {self.config.sensor_id}")
    
    def _on_connect(self, client, userdata, flags, rc):
        """MQTT connection callback"""
        if rc == 0:
            client.subscribe(self.topic)
            logging.info(f"Subscribed to MQTT topic {self.topic}")
    
    def _on_message(self, client, userdata, msg):
        """MQTT message callback"""
        try:
            # Parse JSON message
            message_data = json.loads(msg.payload.decode())
            
            # Extract audio data
            audio_data = np.array(message_data['audio_data'], dtype=np.int16)
            timestamp = datetime.fromisoformat(message_data['timestamp'])
            
            chunk = AudioChunk(
                sensor_id=self.config.sensor_id,
                timestamp=timestamp,
                sample_rate=message_data['sample_rate'],
                channels=message_data['channels'],
                data=audio_data,
                metadata={'source': 'mqtt', 'topic': msg.topic}
            )
            
            self.data_queue.put(chunk)
        except Exception as e:
            logging.error(f"Error processing MQTT message: {e}")
    
    async def read_audio_chunk(self) -> Optional[AudioChunk]:
        """Read audio chunk from MQTT queue"""
        try:
            return self.data_queue.get_nowait()
        except queue.Empty:
            return None
    
    def get_configuration(self) -> SensorConfiguration:
        return self.config
    
    async def calibrate(self) -> bool:
        """Perform MQTT sensor calibration"""
        try:
            if not self.connected:
                return False
            
            # Publish calibration request
            calibration_topic = f"{self.topic}/calibrate"
            calibration_msg = {
                'sensor_id': self.config.sensor_id,
                'command': 'calibrate',
                'timestamp': datetime.now().isoformat()
            }
            
            self.client.publish(calibration_topic, json.dumps(calibration_msg))
            logging.info(f"Calibration request sent for {self.config.sensor_id}")
            return True
        except Exception as e:
            logging.error(f"MQTT calibration error: {e}")
            return False


class HydrophoneManager:
    """Manages multiple hydrophone sensors"""
    
    def __init__(self):
        self.sensors: Dict[str, HydrophoneInterface] = {}
        self.configurations: Dict[str, SensorConfiguration] = {}
        self.data_callbacks: List[Callable[[AudioChunk], None]] = []
        self.running = False
        self.data_task = None
    
    def add_sensor(self, sensor: HydrophoneInterface):
        """Add a hydrophone sensor"""
        config = sensor.get_configuration()
        self.sensors[config.sensor_id] = sensor
        self.configurations[config.sensor_id] = config
        logging.info(f"Added sensor {config.sensor_id} of type {config.sensor_type}")
    
    def remove_sensor(self, sensor_id: str):
        """Remove a hydrophone sensor"""
        if sensor_id in self.sensors:
            del self.sensors[sensor_id]
            del self.configurations[sensor_id]
            logging.info(f"Removed sensor {sensor_id}")
    
    def add_data_callback(self, callback: Callable[[AudioChunk], None]):
        """Add callback for audio data"""
        self.data_callbacks.append(callback)
    
    async def connect_all(self) -> Dict[str, bool]:
        """Connect to all sensors"""
        connection_results = {}
        for sensor_id, sensor in self.sensors.items():
            try:
                result = await sensor.connect()
                connection_results[sensor_id] = result
                if result:
                    logging.info(f"Successfully connected to sensor {sensor_id}")
                else:
                    logging.error(f"Failed to connect to sensor {sensor_id}")
            except Exception as e:
                logging.error(f"Error connecting to sensor {sensor_id}: {e}")
                connection_results[sensor_id] = False
        
        return connection_results
    
    async def disconnect_all(self):
        """Disconnect from all sensors"""
        for sensor_id, sensor in self.sensors.items():
            try:
                await sensor.disconnect()
                logging.info(f"Disconnected from sensor {sensor_id}")
            except Exception as e:
                logging.error(f"Error disconnecting from sensor {sensor_id}: {e}")
    
    async def calibrate_all(self) -> Dict[str, bool]:
        """Calibrate all sensors"""
        calibration_results = {}
        for sensor_id, sensor in self.sensors.items():
            try:
                result = await sensor.calibrate()
                calibration_results[sensor_id] = result
                if result:
                    logging.info(f"Successfully calibrated sensor {sensor_id}")
                else:
                    logging.error(f"Failed to calibrate sensor {sensor_id}")
            except Exception as e:
                logging.error(f"Error calibrating sensor {sensor_id}: {e}")
                calibration_results[sensor_id] = False
        
        return calibration_results
    
    async def start_data_collection(self):
        """Start collecting data from all sensors"""
        self.running = True
        self.data_task = asyncio.create_task(self._data_collection_worker())
        logging.info("Started data collection from all sensors")
    
    async def stop_data_collection(self):
        """Stop collecting data"""
        self.running = False
        if self.data_task:
            await self.data_task
        logging.info("Stopped data collection")
    
    async def _data_collection_worker(self):
        """Background worker for data collection"""
        while self.running:
            try:
                # Collect data from all sensors concurrently
                tasks = []
                for sensor_id, sensor in self.sensors.items():
                    tasks.append(self._read_sensor_data(sensor_id, sensor))
                
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                
                # Small delay to prevent excessive CPU usage
                await asyncio.sleep(0.001)  # 1ms delay
                
            except Exception as e:
                logging.error(f"Error in data collection worker: {e}")
    
    async def _read_sensor_data(self, sensor_id: str, sensor: HydrophoneInterface):
        """Read data from a single sensor"""
        try:
            chunk = await sensor.read_audio_chunk()
            if chunk:
                # Call all registered callbacks
                for callback in self.data_callbacks:
                    try:
                        callback(chunk)
                    except Exception as e:
                        logging.error(f"Error in data callback: {e}")
        except Exception as e:
            logging.error(f"Error reading from sensor {sensor_id}: {e}")


class SensorConfigurationLoader:
    """Loads sensor configurations from files"""
    
    @staticmethod
    def load_from_yaml(config_file: str) -> List[SensorConfiguration]:
        """Load sensor configurations from YAML file"""
        config_path = Path(config_file)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_file}")
        
        with open(config_path, 'r') as f:
            config_data = yaml.safe_load(f)
        
        configurations = []
        for sensor_config in config_data.get('sensors', []):
            config = SensorConfiguration(
                sensor_id=sensor_config['sensor_id'],
                sensor_type=sensor_config['sensor_type'],
                sample_rate=sensor_config['sample_rate'],
                bit_depth=sensor_config['bit_depth'],
                channels=sensor_config['channels'],
                calibration_factor=sensor_config.get('calibration_factor', 1.0),
                frequency_response=sensor_config.get('frequency_response'),
                location=tuple(sensor_config['location']) if 'location' in sensor_config else None,
                metadata=sensor_config.get('metadata', {})
            )
            configurations.append(config)
        
        return configurations
    
    @staticmethod
    def create_sample_config(output_file: str):
        """Create a sample configuration file"""
        sample_config = {
            'sensors': [
                {
                    'sensor_id': 'hydrophone_001',
                    'sensor_type': 'analog',
                    'sample_rate': 48000,
                    'bit_depth': 16,
                    'channels': 1,
                    'calibration_factor': 1.0,
                    'location': [40.7128, -74.0060, -10.0],  # lat, lon, depth
                    'metadata': {
                        'manufacturer': 'OceanSense',
                        'model': 'HS-100',
                        'serial_number': 'OS12345'
                    }
                },
                {
                    'sensor_id': 'hydrophone_002',
                    'sensor_type': 'digital',
                    'sample_rate': 96000,
                    'bit_depth': 24,
                    'channels': 1,
                    'calibration_factor': 0.95,
                    'location': [40.7130, -74.0062, -15.0],
                    'metadata': {
                        'manufacturer': 'AquaTech',
                        'model': 'AT-200',
                        'serial_number': 'AT67890'
                    }
                },
                {
                    'sensor_id': 'hydrophone_003',
                    'sensor_type': 'network',
                    'sample_rate': 48000,
                    'bit_depth': 16,
                    'channels': 1,
                    'calibration_factor': 1.05,
                    'location': [40.7125, -74.0058, -20.0],
                    'metadata': {
                        'manufacturer': 'DeepSea',
                        'model': 'DS-300',
                        'serial_number': 'DS11111',
                        'network_config': {
                            'host': '192.168.1.100',
                            'port': 8080,
                            'protocol': 'tcp'
                        }
                    }
                }
            ]
        }
        
        with open(output_file, 'w') as f:
            yaml.dump(sample_config, f, default_flow_style=False, indent=2)
        
        logging.info(f"Sample configuration created: {output_file}")


class SensorFactory:
    """Factory for creating hydrophone sensor instances"""
    
    @staticmethod
    def create_sensor(config: SensorConfiguration) -> HydrophoneInterface:
        """Create a sensor instance based on configuration"""
        sensor_type = config.sensor_type.lower()
        
        if sensor_type == 'analog':
            adc_device = config.metadata.get('adc_device', '/dev/spidev0.0')
            return AnalogHydrophone(config, adc_device)
        
        elif sensor_type == 'digital':
            port = config.metadata.get('port', '/dev/ttyUSB0')
            baudrate = config.metadata.get('baudrate', 115200)
            return DigitalHydrophone(config, port, baudrate)
        
        elif sensor_type == 'network':
            network_config = config.metadata.get('network_config', {})
            host = network_config.get('host', 'localhost')
            port = network_config.get('port', 8080)
            protocol = network_config.get('protocol', 'tcp')
            return NetworkHydrophone(config, host, port, protocol)
        
        elif sensor_type == 'mqtt':
            mqtt_config = config.metadata.get('mqtt_config', {})
            broker_host = mqtt_config.get('broker_host', 'localhost')
            broker_port = mqtt_config.get('broker_port', 1883)
            topic = mqtt_config.get('topic', 'hydrophone/data')
            return MQTTHydrophone(config, broker_host, broker_port, topic)
        
        else:
            raise ValueError(f"Unsupported sensor type: {sensor_type}")


# Integration with main acoustic system
def create_hydrophone_system(config_file: str = "sensor_config.yaml") -> HydrophoneManager:
    """Create and configure a complete hydrophone system"""
    
    # Create sample config if it doesn't exist
    if not Path(config_file).exists():
        SensorConfigurationLoader.create_sample_config(config_file)
        logging.info(f"Created sample configuration file: {config_file}")
    
    # Load configurations
    configurations = SensorConfigurationLoader.load_from_yaml(config_file)
    
    # Create sensor manager
    manager = HydrophoneManager()
    
    # Create and add sensors
    for config in configurations:
        try:
            sensor = SensorFactory.create_sensor(config)
            manager.add_sensor(sensor)
        except Exception as e:
            logging.error(f"Failed to create sensor {config.sensor_id}: {e}")
    
    return manager


# Example usage and testing
async def test_hydrophone_system():
    """Test the hydrophone system"""
    # Create sensor configurations
    configs = [
        SensorConfiguration(
            sensor_id="test_analog",
            sensor_type="analog",
            sample_rate=48000,
            bit_depth=16,
            channels=1
        ),
        SensorConfiguration(
            sensor_id="test_digital",
            sensor_type="digital", 
            sample_rate=48000,
            bit_depth=16,
            channels=1,
            metadata={'port': '/dev/ttyUSB0'}
        )
    ]
    
    # Create manager
    manager = HydrophoneManager()
    
    # Add sensors
    for config in configs:
        sensor = SensorFactory.create_sensor(config)
        manager.add_sensor(sensor)
    
    # Add data callback
    def data_callback(chunk: AudioChunk):
        print(f"Received audio chunk from {chunk.sensor_id}: {len(chunk.data)} samples")
    
    manager.add_data_callback(data_callback)
    
    # Connect and start
    await manager.connect_all()
    await manager.calibrate_all()
    await manager.start_data_collection()
    
    # Run for a short time
    await asyncio.sleep(5)
    
    # Stop and disconnect
    await manager.stop_data_collection()
    await manager.disconnect_all()


if __name__ == "__main__":
    # Create sample configuration
    SensorConfigurationLoader.create_sample_config("sample_sensors.yaml")
    
    # Run test
    asyncio.run(test_hydrophone_system())