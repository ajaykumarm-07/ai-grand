# 🌊 Underwater Domain Awareness (UDA) - Complete Prototype

A comprehensive single-file prototype implementing full-stack underwater domain awareness with multi-sensor fusion, explainable AI, predictive threat intelligence, and real-time geospatial visualization.

## 🚀 Quick Start

### Prerequisites

```bash
pip install fastapi uvicorn sqlalchemy aiosqlite sqlalchemy-utils httpx jinja2 python-dotenv matplotlib librosa soundfile streamlit folium streamlit_folium pandas
```

**Note:** Not all dependencies are required for basic functionality. The system gracefully handles missing optional dependencies (librosa, matplotlib, etc.).

### Running the System

1. **Start the API Server:**
   ```bash
   uvicorn uda_prototype:app --reload --port 9000
   ```

2. **Launch the Dashboard:**
   ```bash
   streamlit run uda_prototype.py -- --dashboard
   ```

3. **Access the API:**
   - API: http://localhost:9000
   - Interactive Docs: http://localhost:9000/docs
   - Dashboard: http://localhost:8501

## 🏗️ Architecture Overview

### Core Components

1. **Sensor Ingestion API** - FastAPI endpoints for multi-sensor data
2. **Fusion Engine** - Time-window based multi-sensor correlation
3. **Threat Predictor** - Exponential smoothing for threat forecasting
4. **Alert Manager** - Smart alerting with suppression and rate limiting
5. **Explainable AI** - Spectrogram generation and XAI metadata
6. **Dashboard** - Real-time geospatial visualization with Streamlit + Folium

### Sensor Types Supported

- **Hydrophone** - Underwater acoustic sensors
- **Sonar** - Active/passive sonar systems  
- **AIS** - Automatic Identification System (vessel tracking)

### Database Schema

```sql
-- Sensor data ingestion
sensor_data: id, timestamp, sensor_type, sensor_id, lat/lon, confidence, anomaly_score, threat_type, raw_data

-- Fused multi-sensor contacts
fused_contacts: id, timestamp, lat/lon, threat_score, threat_type, confidence, sensor_count, explainability_data

-- Alert management
alerts: id, timestamp, alert_type, severity, message, suppressed, webhook_sent, email_sent

-- Predictive intelligence  
threat_predictions: id, timestamp, prediction_horizon, threat_probability, threat_type, model_version
```

## 🔌 API Reference

### Sensor Ingestion

**POST** `/api/v1/sensors/{sensor_type}`

Where `sensor_type` is one of: `hydrophone`, `sonar`, `ais`

```json
{
  "sensor_id": "HYDRO_001",
  "latitude": 40.7128,
  "longitude": -74.0060,
  "confidence": 0.85,
  "anomaly_score": 0.72,
  "threat_type": "underwater_explosion",
  "raw_data": {
    "frequency_band": "20-2000Hz",
    "amplitude": 0.65,
    "duration": 2.5
  }
}
```

### Data Retrieval

- **GET** `/api/v1/contacts` - Recent fused contacts
- **GET** `/api/v1/alerts` - Recent alerts  
- **GET** `/api/v1/predictions` - Threat predictions
- **GET** `/api/v1/health` - System health check

## 🧠 Multi-Sensor Fusion

### Fusion Algorithm

1. **Time Windowing** - Groups sensor data within configurable time windows (default: 10 seconds)
2. **Spatial Clustering** - Clusters contacts by geographic proximity (default: 1km radius)
3. **Weighted Aggregation** - Combines sensor confidence scores and anomaly scores
4. **Threat Classification** - Determines dominant threat type from contributing sensors

### Configuration

```bash
# Environment variables
UDA_DB=sqlite:///uda.db                 # Database path
UDA_FUSION_WINDOW=10                    # Fusion time window (seconds)
UDA_MIN_SENSORS=2                       # Minimum sensors for fusion
UDA_SUPPRESSION_WINDOW=300              # Alert suppression (seconds)
UDA_ALERT_WEBHOOK=https://example.com   # Webhook URL
UDA_FROM_EMAIL=alerts@example.com       # Email sender
```

## 🎯 Explainable AI Integration

### Spectrogram Generation

For hydrophone sensors, the system generates spectrograms for XAI analysis:

- **Format:** 64x128 pixel spectrograms optimized for Grad-CAM
- **Frequency Range:** 20-2000Hz (configurable)
- **Time Resolution:** 2-second windows
- **Anomaly Enhancement:** High-frequency components added for detected anomalies

### XAI Metadata Structure

```json
{
  "fusion_timestamp": "2024-01-15T14:30:00Z",
  "sensor_contributions": [
    {
      "sensor_id": "HYDRO_001",
      "sensor_type": "hydrophone", 
      "weight": 0.85,
      "anomaly_score": 0.72,
      "spectrogram_ref": {
        "filename": "spec_HYDRO_001_1705326600.png",
        "dimensions": "64x128",
        "format": "spectrogram"
      }
    }
  ],
  "spectrogram_refs": ["spec_HYDRO_001_1705326600.png"]
}
```

## 📊 Predictive Threat Intelligence

### Exponential Smoothing Model

The prototype includes a simple threat prediction model using exponential smoothing:

- **Lookback Period:** 24 hours of historical data
- **Smoothing Factor (α):** 0.3 (configurable)
- **Prediction Horizon:** 1 hour (configurable)
- **Output:** Threat probability (0-1) with sigmoid transformation

### Model Extension Points

```python
class ThreatPredictor:
    def predict_threat_probability(self, horizon_seconds=3600):
        # Replace with production ML models:
        # - LSTM for time series forecasting
        # - Random Forest for multi-feature prediction
        # - Transformer models for sequence analysis
        pass
```

## 🚨 Alert Management

### Severity Levels

- **Critical** (≥0.8): Immediate response required
- **High** (≥0.6): Urgent investigation needed  
- **Medium** (≥0.4): Monitor and assess
- **Low** (<0.4): Background awareness

### Alert Suppression

- **Rate Limiting:** Prevents alert flooding
- **Suppression Window:** Configurable cooldown period (default: 5 minutes)
- **Multi-Channel Delivery:** Webhooks, email, SMS (stubs provided)

## 🗺️ Geospatial Dashboard

### Features

- **Real-time Map:** Folium-based interactive map with threat markers
- **Alert Feed:** Live alert stream with severity indicators
- **Threat Intelligence:** Current threat probability and predictions
- **Timeline Charts:** Historical threat score visualization
- **Statistics Panel:** Key metrics and counts

### Map Markers

- 🔴 **Red** - Critical threats (score ≥ 0.8)
- 🟠 **Orange** - High threats (score ≥ 0.6)
- 🟡 **Yellow** - Medium threats (score ≥ 0.4)
- 🟢 **Green** - Low threats (score < 0.4)

## 🔧 Development & Testing

### Sample Data Generation

```python
# Example hydrophone data
curl -X POST "http://localhost:9000/api/v1/sensors/hydrophone" \
     -H "Content-Type: application/json" \
     -d '{
       "sensor_id": "HYDRO_001",
       "latitude": 40.7128,
       "longitude": -74.0060,
       "confidence": 0.85,
       "anomaly_score": 0.72,
       "threat_type": "underwater_explosion"
     }'
```

### Background Processing

The system runs three background workers:

1. **Fusion Worker** - Processes sensor fusion every 5 seconds
2. **Prediction Worker** - Generates threat predictions every minute  
3. **Alert Worker** - Processes and sends alerts every 10 seconds

### Health Monitoring

```bash
curl http://localhost:9000/api/v1/health
```

Returns system status, database connectivity, and record counts.

## 🚢 Production Deployment

### Docker Support

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY uda_prototype.py .
EXPOSE 9000

CMD ["uvicorn", "uda_prototype:app", "--host", "0.0.0.0", "--port", "9000"]
```

### Scaling Considerations

1. **Database:** Replace SQLite with PostgreSQL for production
2. **Caching:** Add Redis for rate limiting and session management
3. **Message Queue:** Use Celery/RabbitMQ for background processing
4. **Load Balancing:** Deploy multiple API instances behind nginx
5. **Monitoring:** Add Prometheus metrics and Grafana dashboards

### Edge Deployment

The prototype is designed for edge deployment scenarios:

- **Lightweight:** Single-file deployment
- **Minimal Dependencies:** Graceful degradation for missing packages
- **Local Storage:** SQLite for disconnected operation
- **Resource Efficient:** Async processing with configurable workers

## 🔬 Machine Learning Integration

### Model Replacement Points

1. **Anomaly Detection:** Replace simple thresholding with trained models
2. **Threat Classification:** Add multi-class neural networks
3. **Sensor Fusion:** Implement learned fusion weights
4. **Prediction Models:** Replace exponential smoothing with deep learning

### Training Data Pipeline

```python
# Extension point for ML model training
class MLModelTrainer:
    def train_anomaly_detector(self, sensor_data):
        # Implement VAE, Isolation Forest, or custom models
        pass
        
    def train_threat_classifier(self, labeled_contacts):
        # Implement CNN, RNN, or ensemble models  
        pass
```

## 📈 Performance Specifications

- **Sensor Ingestion:** Sub-100ms latency for individual sensor records
- **Fusion Processing:** Real-time processing within 10-second windows
- **Alert Generation:** <1 second from threat detection to alert
- **Dashboard Updates:** 30-second refresh cycle with live data
- **Database:** Supports 1000+ sensor records per minute

## 🔐 Security Considerations

### Production Security Checklist

- [ ] Add API authentication (JWT tokens, API keys)
- [ ] Implement HTTPS/TLS encryption
- [ ] Add input validation and sanitization  
- [ ] Enable database encryption at rest
- [ ] Add audit logging for all operations
- [ ] Implement rate limiting per client
- [ ] Add CORS configuration for web dashboard

## 🤝 Contributing

### Extension Areas

1. **New Sensor Types:** Add support for additional sensor modalities
2. **ML Models:** Implement production-grade anomaly detection
3. **Visualization:** Enhanced dashboard features and analytics
4. **Integration:** Connect with external threat intelligence feeds
5. **Performance:** Optimize fusion algorithms and database queries

### Code Structure

```
uda_prototype.py
├── Database Models (SQLAlchemy)
├── API Models (Pydantic) 
├── Core Processing Classes
│   ├── SensorFusionEngine
│   ├── ThreatPredictor
│   └── AlertManager
├── Background Processing
├── FastAPI Application
└── Streamlit Dashboard
```

## 📚 References

- **Multi-Sensor Fusion:** Kalman filtering, particle filters, evidence theory
- **Explainable AI:** Grad-CAM, SHAP, LIME for model interpretability
- **Maritime Security:** UNCLOS, IMO guidelines, naval threat assessment
- **Edge Computing:** Lightweight ML, distributed processing, offline operation

## 📞 Support

For questions, feature requests, or bug reports:

1. Check the health endpoint: `/api/v1/health`
2. Review logs for error messages
3. Verify all dependencies are installed
4. Test with sample data using the provided examples

---

**🌊 UDA Prototype v1.0** - Comprehensive underwater domain awareness for maritime security operations.