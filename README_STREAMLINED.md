# 🌊 Real-time Underwater Acoustic Anomaly Detection System
*Streamlined Architecture for Sub-100ms Latency*

## 📋 Overview

A production-ready real-time underwater acoustic anomaly detection system designed for maritime security applications. Features **sub-100ms latency**, modular hydrophone integration, and comprehensive performance monitoring with an intuitive Streamlit interface.

### 🎯 Key Capabilities

- **⚡ Sub-100ms Inference Latency** - Optimized for real-time threat detection
- **🔧 Modular Hydrophone Support** - Analog, Digital, Network, and MQTT sensors
- **🎯 Binary Anomaly Detection** - Normal vs Anomaly classification (underwater explosions, drones)
- **📊 Live Performance Monitoring** - Real-time metrics, alerts, and system health
- **🖥️ Interactive GUI** - Streamlit-based interface with live visualization
- **🚀 Edge Deployment Ready** - TensorFlow Lite optimization for edge devices

## 🏗️ Streamlined Architecture

```
src/
 ├── data_pipeline.py        # 📡 Streaming + preprocessing
 ├── model.py                # 🤖 Build/load/save model
 ├── inference.py            # ⚡ Real-time classification
 ├── gui_app.py              # 🖥️ Streamlit front-end
 ├── monitor.py              # 📊 Logging + performance tracking
 ├── utils.py                # 🛠️ Shared utilities
 └── main.py                 # 🚀 Main entry point
```

### 🔄 Data Flow

```mermaid
graph TD
    A[Hydrophone Sensors] --> B[data_pipeline.py]
    B --> C[inference.py]
    C --> D[gui_app.py]
    C --> E[monitor.py]
    F[model.py] --> C
    G[utils.py] --> B
    G --> C
    G --> D
    H[main.py] --> D
```

## 🚀 Quick Start

### 1. Installation
```bash
# Clone repository
git clone <repository-url>
cd "AI GRAND PS2"

# Install dependencies
pip install -r requirements.txt

# Create default configuration
python src/main.py --create-config
```

### 2. Launch GUI Application
```bash
# Start interactive GUI
streamlit run src/gui_app.py

# OR use main entry point
python src/main.py --mode gui
```

### 3. Run Headless (CLI Mode)
```bash
# Run in background with logging
python src/main.py --mode cli --config config.yaml
```

## 🎮 Using the System

### GUI Interface

#### 🎯 Live Detection Tab
- **Real-time Classification**: View live normal/anomaly predictions
- **Performance Metrics**: Monitor detection rate, latency, compliance
- **Live Spectrogram**: Visualize audio frequency content
- **Event Timeline**: Track recent detection events

#### 📊 Performance Tab
- **Latency Monitoring**: Sub-100ms performance tracking
- **Confidence Analysis**: Prediction confidence distribution
- **Compliance Metrics**: Target latency adherence rates
- **System Resources**: CPU, memory, disk usage

#### 🔧 System Status Tab
- **Component Health**: Inference engine, data pipeline, alerts
- **Sensor Management**: Connected hydrophones status
- **Model Information**: Framework, type, performance stats

#### 📋 Logs & Alerts Tab
- **Alert History**: Recent anomaly detections
- **Detection Statistics**: Summary of system activity
- **System Logs**: Real-time event logging

### Configuration

#### System Configuration (`config.yaml`)
```yaml
# Audio processing settings
audio:
  sample_rate: 48000
  n_mels: 128
  target_length: 94

# Model settings
model:
  framework: tensorflow  # or pytorch
  model_type: cnn        # cnn, transformer, hybrid
  input_shape: [128, 94, 1]

# Real-time inference
inference:
  target_latency_ms: 100
  confidence_threshold: 0.7
  batch_size: 1

# Data pipeline
data_pipeline:
  use_simulation: true   # Set false for real sensors
  chunk_duration: 1.0
  anomaly_probability: 0.2

# Performance monitoring
monitoring:
  track_system_resources: true
  monitor_interval_seconds: 1.0
  max_metrics_history: 10000

# Alert system
alerts:
  alert_threshold: 0.8
  alert_cooldown_seconds: 5.0
```

#### Sensor Configuration (`sensor_config.yaml`)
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
      adc_device: "/dev/spidev0.0"

  - sensor_id: "hydrophone_002"
    sensor_type: "network"
    sample_rate: 48000
    bit_depth: 16
    channels: 1
    location: [40.7130, -74.0062, -15.0]
    metadata:
      network_config:
        host: "192.168.1.100"
        port: 8080
        protocol: "tcp"
```

## 🔧 Module Details

### 📡 data_pipeline.py
**Streaming Data Ingestion & Preprocessing**

```python
from data_pipeline import create_data_pipeline

# Create pipeline with simulation
pipeline = create_data_pipeline(config, use_simulation=True)

# Add processing callback
pipeline.add_data_callback(process_audio_chunk)

# Start streaming
await pipeline.start()
```

**Key Features:**
- Multi-sensor hydrophone support
- Real-time mel spectrogram extraction
- Circular buffer processing
- Automatic normalization
- Queue-based data flow

### 🤖 model.py
**Model Management & Inference**

```python
from model import ModelManager

# Create model manager
manager = ModelManager(config)

# Build or load model
manager.build_model()  # New model
manager.load_model("checkpoints/detector.h5")  # Pretrained

# Make predictions
result = manager.predict(features)
# Returns: {'class_id': 1, 'class_name': 'anomaly', 'confidence': 0.85, 'is_anomaly': True}
```

**Supported Architectures:**
- **CNN**: Convolutional neural network
- **Transformer**: Multi-head attention model  
- **Hybrid**: CNN + Transformer combination

**Frameworks:**
- **TensorFlow**: Primary for production (optimized inference)
- **PyTorch**: Alternative for development

### ⚡ inference.py
**Real-time Classification Engine**

```python
from inference import InferenceController

# Create controller
controller = InferenceController(config)

# Setup components
controller.setup_data_pipeline(pipeline_config)
controller.setup_model(model_config, model_path)

# Add alert callback
controller.add_alert_callback(handle_alert)

# Start real-time processing
await controller.start()
```

**Performance Features:**
- Sub-100ms target latency
- Multi-threaded processing
- Queue-based architecture
- Performance tracking
- Alert generation

### 📊 monitor.py
**Performance Tracking & System Monitoring**

```python
from monitor import PerformanceTracker

# Create tracker
tracker = PerformanceTracker(config)

# Track inference performance
tracker.track_inference(latency_ms=45.2, confidence=0.89, is_anomaly=True)

# Get statistics
stats = tracker.get_stats()
# Returns: latency stats, compliance rates, system resources
```

**Monitoring Capabilities:**
- Inference latency tracking
- System resource monitoring
- Alert generation
- Metrics export
- Real-time statistics

### 🛠️ utils.py
**Shared Utilities & Helpers**

```python
from utils import AudioUtils, ConfigManager, DataUtils

# Generate synthetic test data
audio = AudioUtils.generate_synthetic_audio(1.0, 48000, 'drone')

# Extract features
mel_spec = AudioUtils.extract_mel_spectrogram(audio, audio_config)

# Manage configuration
config = ConfigManager.create_default_config()
ConfigManager.save_config(config, 'config.yaml')
```

## 🌊 Hydrophone Integration

### Supported Sensor Types

#### 1. Analog Hydrophones (ADC)
```python
from data_pipeline import AnalogHydrophone

sensor = AnalogHydrophone(config, adc_device="/dev/spidev0.0")
```

#### 2. Digital Hydrophones (Serial/USB)
```python
from data_pipeline import DigitalHydrophone

sensor = DigitalHydrophone(config, port="/dev/ttyUSB0", baudrate=115200)
```

#### 3. Network Hydrophones (TCP/UDP)
```python
from data_pipeline import NetworkHydrophone

sensor = NetworkHydrophone(config, host="192.168.1.100", port=8080, protocol="tcp")
```

#### 4. MQTT Hydrophones
```python
from data_pipeline import MQTTHydrophone

sensor = MQTTHydrophone(config, broker_host="localhost", topic="hydrophone/data")
```

### Adding Custom Sensors

```python
from data_pipeline import HydrophoneInterface, AudioChunk

class CustomHydrophone(HydrophoneInterface):
    async def connect(self) -> bool:
        # Implement connection logic
        pass
    
    async def read_audio_chunk(self) -> Optional[AudioChunk]:
        # Implement data reading
        pass
    
    async def calibrate(self) -> bool:
        # Implement calibration
        pass
```

## 🎯 Anomaly Detection

### Binary Classification

The system performs binary classification:
- **Normal**: Ambient ocean noise, ship engines, natural sounds
- **Anomaly**: Underwater explosions, drone signatures, intrusions

### Acoustic Signatures

#### Drone Detection
- **Frequency**: 1200-1800 Hz carrier
- **Modulation**: 5 Hz amplitude modulation
- **Pattern**: Continuous tonal signature

#### Explosion Detection
- **Pattern**: Broadband impulse
- **Characteristics**: Rapid onset, exponential decay
- **Duration**: 0.1-2.0 seconds

## 📊 Performance Optimization

### Target Specifications
- **Inference Latency**: < 100ms (target: 50ms)
- **Detection Rate**: 10-20 Hz continuous
- **Memory Usage**: < 2GB total system
- **CPU Usage**: < 50% on modern processors

### Optimization Strategies

#### Model Optimization
```python
# TensorFlow Lite quantization
deployment_pipeline.optimize_model("int8", model_path, output_path)

# Dynamic quantization
deployment_pipeline.optimize_model("dynamic", model_path, output_path)
```

#### System Tuning
```yaml
# config.yaml - Performance tuning
inference:
  target_latency_ms: 80     # Tighter latency target
  batch_size: 1             # Minimize batch delay
  input_queue_size: 10      # Reduce memory usage

data_pipeline:
  chunk_duration: 0.5       # Smaller chunks for lower latency
  raw_queue_size: 20        # Reduce buffering
```

## 🚨 Alert System

### Alert Levels
- **INFO**: General system events
- **WARNING**: Performance degradation, high latency
- **ERROR**: Component failures, connection issues
- **CRITICAL**: Security threats, system failures

### Alert Configuration
```yaml
alerts:
  alert_threshold: 0.8      # Confidence threshold for alerts
  alert_cooldown_seconds: 5.0  # Prevent alert spam
```

### Custom Alert Handlers
```python
def custom_alert_handler(result):
    if result.is_anomaly and result.confidence > 0.9:
        # Send email, webhook, etc.
        send_security_alert(result)

controller.add_alert_callback(custom_alert_handler)
```

## 🧪 Testing & Validation

### Synthetic Data Testing
```python
# Test with simulated hydrophone data
python src/main.py --mode cli --config test_config.yaml
```

### Performance Benchmarking
```python
from monitor import PerformanceTracker

# Run latency benchmark
tracker = PerformanceTracker({'target_latency_ms': 100})
tracker.start()
# ... run inference tests
stats = tracker.get_stats()
print(f"Average latency: {stats['inference_latency']['mean_ms']:.1f}ms")
```

### Unit Testing
```bash
# Run test suite
python -m pytest tests/ -v

# Test specific module
python -m pytest tests/test_inference.py -v
```

## 🚀 Deployment

### Local Development
```bash
# Run with simulated data
python src/main.py --mode gui

# Test CLI mode
python src/main.py --mode cli --log-level DEBUG
```

### Production Deployment
```bash
# Install production dependencies
pip install -r requirements.txt

# Configure real sensors
cp sensor_config.yaml.example sensor_config.yaml
# Edit sensor configurations

# Start system
python src/main.py --mode cli --config production_config.yaml
```

### Edge Deployment
```python
# Optimize model for edge devices
from model_deployment import ModelDeploymentPipeline

pipeline = ModelDeploymentPipeline()
pipeline.optimize_model("tflite_int8", "model.h5", "model_optimized.tflite")
```

## 🛠️ Troubleshooting

### Common Issues

#### High Latency (>100ms)
```bash
# Check system resources
htop

# Reduce model complexity
# Edit config.yaml: model.model_type = "cnn"  # Instead of "transformer"

# Optimize queue sizes
# Edit config.yaml: inference.input_queue_size = 10
```

#### Sensor Connection Failures
```bash
# Check device permissions (Linux)
sudo usermod -a -G dialout $USER  # For serial devices

# Test sensor connectivity
python -c "from data_pipeline import test_sensors; test_sensors()"
```

#### Memory Issues
```bash
# Monitor memory usage
python -c "from monitor import PerformanceTracker; tracker = PerformanceTracker({}); tracker.start()"

# Reduce buffer sizes
# Edit config.yaml: data_pipeline.raw_queue_size = 20
```

### Debug Mode
```bash
# Enable debug logging
python src/main.py --mode cli --log-level DEBUG

# Check logs
tail -f logs/acoustic_system.log
```

## 📈 Performance Metrics

### Real-time Monitoring
- **Inference Latency**: Mean, P95, P99 percentiles
- **Throughput**: Detections per second
- **Accuracy**: Confidence scores, anomaly rates
- **System Health**: CPU, memory, disk usage

### Compliance Tracking
- **Latency Compliance**: % of inferences under target
- **Uptime**: System availability
- **Alert Response**: Time to detection and notification

## 🤝 Contributing

### Development Setup
```bash
# Install development dependencies
pip install -r requirements.txt
pip install pytest black flake8

# Format code
black src/

# Run linting
flake8 src/

# Run tests
pytest tests/
```

### Adding Features
1. Follow modular architecture pattern
2. Add comprehensive logging and monitoring
3. Include unit tests
4. Update documentation

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

For technical support:
- Check troubleshooting section
- Review system logs in `logs/`
- Create GitHub issues for bugs
- Check performance monitoring dashboard

---

**🌊 Real-time underwater threat detection with sub-100ms precision!**