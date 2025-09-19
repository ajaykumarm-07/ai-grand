# 🌊 Real-time Underwater Acoustic Anomaly Detection System

## Overview

A comprehensive real-time underwater acoustic anomaly detection system with **sub-100ms latency**, featuring an interactive Streamlit GUI, advanced performance monitoring, and modular architecture for seamless integration with real hydrophone sensors.

## 🚀 Key Features

### ⚡ Real-time Processing
- **Sub-100ms latency** acoustic detection
- Optimized circular buffer processing
- Multi-threaded architecture for maximum performance
- TensorFlow and TensorFlow Lite integration

### 🎯 Interactive GUI
- **Live audio classification** with real-time updates
- **Dynamic spectrogram visualization**
- Real-time performance dashboards
- Event logging and alert management

### 📊 Performance Monitoring
- **Comprehensive metrics collection** (latency, throughput, system resources)
- **Live progress logging** with multiple output targets
- **Intelligent alerting system** with configurable thresholds
- **Real-time dashboards** with Plotly visualizations

### 🔧 Modular Hydrophone Integration
- **Multiple sensor types**: Analog, Digital, Network, MQTT
- **Plug-and-play architecture** for easy sensor addition
- **Automatic calibration** and configuration management
- **Scalable data streaming** with concurrent sensor support

### 🚀 Model Deployment & Optimization
- **TensorFlow Lite optimization** (Dynamic, INT8, Float16)
- **ONNX export** for cross-platform deployment
- **Edge device optimization** (TPU, ARM, embedded systems)
- **Model versioning** and checkpoint management

## 📁 System Architecture

```
src/
├── realtime_acoustic_system.py    # Core real-time processing engine
├── realtime_gui.py               # Interactive Streamlit interface
├── performance_monitor.py        # Advanced monitoring & alerting
├── hydrophone_integration.py     # Modular sensor integration
├── model_deployment.py          # Deployment & optimization pipeline
└── integrated_system.py         # Complete system integration
```

## 🛠️ Installation & Setup

### Prerequisites
```bash
Python 3.8+
CUDA 11.0+ (optional, for GPU acceleration)
```

### Quick Start
```bash
# 1. Clone the repository
git clone <repository-url>
cd "AI GRAND PS2"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the complete system
streamlit run src/integrated_system.py
```

### Manual Component Testing
```bash
# Test core acoustic system
python src/realtime_acoustic_system.py

# Test performance monitoring
python src/performance_monitor.py

# Test hydrophone integration
python src/hydrophone_integration.py
```

## 🎮 Usage Guide

### 1. Launch the Integrated System
```bash
streamlit run src/integrated_system.py
```

### 2. System Control Panel
- **Start/Stop System**: Use sidebar controls
- **Monitor Components**: View real-time component status
- **Configure Settings**: Adjust refresh rates and display options

### 3. Live Detection Tab
- **Real-time Classification**: View live anomaly detection results
- **Performance Metrics**: Monitor detection rate, latency, and accuracy
- **Live Spectrogram**: Visualize audio frequency content in real-time

### 4. Performance Monitor Tab
- **System Alerts**: View critical alerts and warnings
- **Latency Tracking**: Monitor sub-100ms performance requirements
- **Resource Usage**: Track CPU, memory, and system performance
- **Live Logs**: View system events and debug information

### 5. Hydrophone Sensors Tab
- **Sensor Management**: Add, configure, and monitor hydrophone sensors
- **Connection Status**: View real-time sensor connectivity
- **Calibration**: Perform sensor calibration and configuration

### 6. Model Deployment Tab
- **Optimization**: Deploy optimized models for edge devices
- **Performance Comparison**: Compare optimization strategies
- **Version Management**: Track model versions and deployments

## 🔧 Configuration

### Sensor Configuration
Create `sensor_config.yaml`:
```yaml
sensors:
  - sensor_id: "hydrophone_001"
    sensor_type: "analog"
    sample_rate: 48000
    bit_depth: 16
    channels: 1
    location: [40.7128, -74.0060, -10.0]  # lat, lon, depth
    metadata:
      manufacturer: "OceanSense"
      model: "HS-100"
```

### System Configuration
```python
# In realtime_acoustic_system.py
config = SystemConfig(
    sample_rate=48000,
    chunk_size=4800,        # 100ms at 48kHz
    target_latency_ms=100,
    buffer_size=10
)
```

### Performance Thresholds
```python
# Alert thresholds
alert_rules = {
    'latency_critical': {
        'threshold': 100.0,  # 100ms
        'severity': 'critical'
    },
    'memory_usage': {
        'threshold': 85.0,   # 85%
        'severity': 'warning'
    }
}
```

## 🌊 Hydrophone Integration

### Supported Sensor Types

#### 1. Analog Hydrophones
```python
from hydrophone_integration import AnalogHydrophone, SensorConfiguration

config = SensorConfiguration(
    sensor_id="analog_01",
    sensor_type="analog",
    sample_rate=48000,
    bit_depth=16,
    channels=1
)

sensor = AnalogHydrophone(config, adc_device="/dev/spidev0.0")
```

#### 2. Digital Hydrophones (Serial/USB)
```python
sensor = DigitalHydrophone(config, port="/dev/ttyUSB0", baudrate=115200)
```

#### 3. Network Hydrophones (TCP/UDP)
```python
sensor = NetworkHydrophone(config, host="192.168.1.100", port=8080, protocol="tcp")
```

#### 4. MQTT Hydrophones
```python
sensor = MQTTHydrophone(config, broker_host="localhost", topic="hydrophone/data")
```

### Adding Custom Sensors
```python
class CustomHydrophone(HydrophoneInterface):
    async def connect(self) -> bool:
        # Implement connection logic
        pass
    
    async def read_audio_chunk(self) -> Optional[AudioChunk]:
        # Implement data reading
        pass
```

## 📊 Performance Monitoring

### Real-time Metrics
- **Inference Latency**: Track sub-100ms processing times
- **Detection Rate**: Monitor anomaly detection frequency
- **System Resources**: CPU, memory, disk usage
- **Data Throughput**: Audio data processing rates

### Alerting System
- **Latency Alerts**: Automatic warnings when exceeding 100ms
- **Resource Alerts**: Monitor system resource usage
- **Component Health**: Track component status and errors
- **Custom Thresholds**: Configurable alert conditions

### Live Logging
```python
# Example logging
logger.log("INFO", "System started successfully", "acoustic_engine")
logger.log("WARNING", "High latency detected: 120ms", "detector")
logger.log("ERROR", "Sensor connection failed", "hydrophone_001")
```

## 🚀 Model Deployment

### Edge Optimization Strategies

#### TensorFlow Lite Optimization
```python
# Dynamic quantization
deployment_pipeline.optimize_model("dynamic", input_model_path, output_path)

# INT8 quantization
deployment_pipeline.optimize_model("int8", input_model_path, output_path)

# Float16 quantization
deployment_pipeline.optimize_model("float16", input_model_path, output_path)
```

#### Target Devices
- **Edge TPU**: Google Coral development boards
- **Raspberry Pi**: ARM-based edge computing
- **NVIDIA Jetson**: GPU-accelerated edge devices
- **ARM Cortex**: Embedded microcontrollers
- **Generic CPU**: Standard x86/x64 processors

### Model Versioning
```python
# Save checkpoint with metadata
deployment_pipeline.checkpoint_manager.save_checkpoint(
    model=trained_model,
    checkpoint_name="underwater_detector_v2",
    version="2.1.0",
    performance_metrics={"accuracy": 0.94, "latency_ms": 45}
)
```

## 🔍 Testing & Validation

### Latency Testing
```python
# Run latency benchmark
python -c "
from realtime_acoustic_system import run_latency_benchmark
run_latency_benchmark(duration_seconds=60)
"
```

### System Integration Test
```python
# Full system test
python src/integrated_system.py --test-mode
```

### Performance Benchmarks
```python
# Benchmark all optimizations
python src/model_deployment.py --benchmark
```

## 📈 Performance Specifications

### Latency Requirements
- **Target Latency**: < 100ms end-to-end
- **Processing Latency**: < 50ms for inference
- **Network Latency**: < 20ms for sensor data
- **GUI Update Rate**: 10-15 Hz real-time updates

### Throughput Capabilities
- **Audio Processing**: Up to 192 kHz sample rate
- **Concurrent Sensors**: 8+ hydrophones simultaneously
- **Detection Rate**: 10-20 Hz continuous detection
- **Data Bandwidth**: 1+ MB/s per sensor

### Resource Usage
- **Memory**: < 2GB RAM for complete system
- **CPU**: < 50% utilization on modern processors
- **Storage**: < 100MB for optimized models
- **Network**: < 10 Mbps per sensor

## 🐛 Troubleshooting

### Common Issues

#### 1. High Latency (>100ms)
```bash
# Check system resources
python -c "from performance_monitor import SystemMonitor; SystemMonitor().check_resources()"

# Optimize model
python src/model_deployment.py --optimize --target-latency 80
```

#### 2. Sensor Connection Failures
```bash
# Test sensor connectivity
python src/hydrophone_integration.py --test-sensors

# Check permissions (Linux)
sudo usermod -a -G dialout $USER  # For serial devices
```

#### 3. Memory Issues
```bash
# Monitor memory usage
python -c "from performance_monitor import PerformanceDashboard; dashboard.render()"

# Reduce buffer sizes in configuration
```

### Debug Mode
```bash
# Enable debug logging
export LOG_LEVEL=DEBUG
streamlit run src/integrated_system.py
```

## 🤝 Contributing

### Development Setup
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
python -m pytest tests/

# Code formatting
black src/
flake8 src/
```

### Adding New Features
1. Follow the modular architecture pattern
2. Add comprehensive logging and monitoring
3. Include performance benchmarks
4. Update documentation

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

For technical support and questions:
- Create an issue in the repository
- Check the troubleshooting section
- Review system logs in the performance monitor

## 🎯 Maritime Security Applications

This system is designed for:
- **Harbor Security**: Detecting unauthorized underwater vehicles
- **Port Protection**: Monitoring for acoustic threats
- **Marine Research**: Analyzing marine life acoustics
- **Environmental Monitoring**: Tracking underwater noise pollution
- **Defense Applications**: Naval security and surveillance

---

**🌊 Dive into real-time underwater acoustic detection with sub-100ms precision!**