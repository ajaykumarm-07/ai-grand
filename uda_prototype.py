"""
Underwater Domain Awareness (UDA) - Complete Prototype
Single-file project scaffold implementing a full-stack prototype:
- FastAPI ingestion API for multisensor feeds (hydrophone, sonar, AIS)
- SQLite (SQLAlchemy) persistence and ORM models
- Simple multisensor fusion engine with time-window aggregation and threat scoring
- Explainable AI hooks: acoustic spectrogram generation + placeholder saliency export (for Grad-CAM/SHAP)
- Predictive threat intelligence: simple forecasting using exponential smoothing (stub for ML model)
- Alerting pipeline: webhooks + email stubs + suppression/rate-limiting
- Streamlit geospatial dashboard (separate script output) that reads DB and visualizes contacts on a map
- Background workers using asyncio tasks and FastAPI BackgroundTasks
- Clear extension points for production (Redis, Postgres, real ML models, Docker, edge deployment)

How to use:
- Requirements (pip): fastapi uvicorn sqlalchemy aiosqlite sqlalchemy-utils httpx jinja2 python-dotenv matplotlib librosa soundfile streamlit folium streamlit_folium
  (Not all are required to explore; placeholders provided for heavy deps)
- Run the API: uvicorn uda_prototype:app --reload --port 9000
- Run Streamlit dashboard: streamlit run uda_prototype.py -- --dashboard (or see README section below)

This is a prototype for rapid iteration. Replace stubs with real models and production infra.
"""

import os
import asyncio
import time
import math
import json
import uuid
import sys
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, BackgroundTasks, HTTPException, Body
from pydantic import BaseModel, ConfigDict

# Persistence (SQLAlchemy synchronous for simplicity in prototype)
from sqlalchemy import (
    create_engine, Column, Integer, String, Float, DateTime, JSON, Text, Boolean
)
from sqlalchemy.orm import declarative_base, sessionmaker

# For audio/spectrogram placeholder
import numpy as np

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# Optional: librosa for real spectrograms (commented out if not installed)
try:
    import librosa
    import librosa.display
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

# For HTTP requests
try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

# -----------------------------
# Config (env)
# -----------------------------
DB_PATH = os.getenv("UDA_DB", "sqlite:///uda.db")
WEBHOOK_URL = os.getenv("UDA_ALERT_WEBHOOK")
FROM_EMAIL = os.getenv("UDA_FROM_EMAIL", "oncall@example.com")
SUPPRESSION_WINDOW = int(os.getenv("UDA_SUPPRESSION_WINDOW", "300"))  # 5 minutes
FUSION_TIME_WINDOW = int(os.getenv("UDA_FUSION_WINDOW", "10"))  # 10 seconds
MIN_SENSORS_FOR_FUSION = int(os.getenv("UDA_MIN_SENSORS", "2"))

# -----------------------------
# Database Models
# -----------------------------
Base = declarative_base()


class SensorData(Base):
    __tablename__ = "sensor_data"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, default=datetime.utcnow)
    sensor_type = Column(String(50), nullable=False)  # hydrophone, sonar, ais
    sensor_id = Column(String(100), nullable=False)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    confidence = Column(Float, default=0.0)
    anomaly_score = Column(Float, default=0.0)
    threat_type = Column(String(100), nullable=True)  # underwater_explosion, drone, vessel
    raw_data = Column(JSON, nullable=True)
    processed = Column(Boolean, default=False)


class FusedContact(Base):
    __tablename__ = "fused_contacts"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, default=datetime.utcnow)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    threat_score = Column(Float, default=0.0)
    threat_type = Column(String(100), nullable=True)
    confidence = Column(Float, default=0.0)
    sensor_count = Column(Integer, default=1)
    contributing_sensors = Column(JSON, nullable=True)
    explainability_data = Column(JSON, nullable=True)  # XAI metadata


class Alert(Base):
    __tablename__ = "alerts"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, default=datetime.utcnow)
    alert_type = Column(String(100), nullable=False)
    severity = Column(String(20), nullable=False)  # low, medium, high, critical
    message = Column(Text, nullable=False)
    contact_id = Column(Integer, nullable=True)
    suppressed = Column(Boolean, default=False)
    webhook_sent = Column(Boolean, default=False)
    email_sent = Column(Boolean, default=False)


class ThreatPrediction(Base):
    __tablename__ = "threat_predictions"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, default=datetime.utcnow)
    prediction_horizon = Column(Integer, default=3600)  # seconds
    threat_probability = Column(Float, default=0.0)
    threat_type = Column(String(100), nullable=True)
    model_version = Column(String(50), default="exp_smoothing_v1")
    prediction_data = Column(JSON, nullable=True)


# Database setup
engine = create_engine(DB_PATH, echo=False)
SessionLocal = sessionmaker(bind=engine)

# Create all tables
Base.metadata.create_all(bind=engine)

# -----------------------------
# Pydantic Models (API)
# -----------------------------
class SensorDataInput(BaseModel):
    model_config = ConfigDict(extra='allow')
    
    sensor_type: str  # hydrophone, sonar, ais
    sensor_id: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    confidence: float = 0.0
    anomaly_score: float = 0.0
    threat_type: Optional[str] = None
    raw_data: Optional[Dict[str, Any]] = None


class ContactResponse(BaseModel):
    id: int
    timestamp: datetime
    latitude: float
    longitude: float
    threat_score: float
    threat_type: Optional[str]
    confidence: float
    sensor_count: int


class AlertResponse(BaseModel):
    id: int
    timestamp: datetime
    alert_type: str
    severity: str
    message: str
    suppressed: bool


# -----------------------------
# Core Processing Classes
# -----------------------------
class SensorFusionEngine:
    """Simple multisensor fusion with time-window aggregation"""
    
    def __init__(self, db_session):
        self.db = db_session
        
    def fuse_recent_data(self, time_window_seconds: int = FUSION_TIME_WINDOW):
        """Fuse sensor data within time window"""
        cutoff_time = datetime.utcnow() - timedelta(seconds=time_window_seconds)
        
        # Get unprocessed sensor data within time window
        recent_data = self.db.query(SensorData).filter(
            SensorData.timestamp >= cutoff_time,
            SensorData.processed == False
        ).all()
        
        if len(recent_data) < MIN_SENSORS_FOR_FUSION:
            return []
            
        # Group by approximate location (simple clustering)
        location_groups = self._cluster_by_location(recent_data)
        
        fused_contacts = []
        for group in location_groups:
            if len(group) >= MIN_SENSORS_FOR_FUSION:
                contact = self._create_fused_contact(group)
                if contact:
                    fused_contacts.append(contact)
                    
        # Mark processed
        for data in recent_data:
            data.processed = True
            
        self.db.commit()
        return fused_contacts
        
    def _cluster_by_location(self, data_points, max_distance_km: float = 1.0):
        """Simple clustering by geographic proximity"""
        clusters = []
        
        for point in data_points:
            if not point.latitude or not point.longitude:
                continue
                
            # Find existing cluster within distance
            added_to_cluster = False
            for cluster in clusters:
                if self._calculate_distance(
                    point.latitude, point.longitude,
                    cluster[0].latitude, cluster[0].longitude
                ) <= max_distance_km:
                    cluster.append(point)
                    added_to_cluster = True
                    break
                    
            if not added_to_cluster:
                clusters.append([point])
                
        return clusters
        
    def _calculate_distance(self, lat1, lon1, lat2, lon2):
        """Haversine distance in kilometers"""
        R = 6371  # Earth radius in km
        
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = (math.sin(dlat/2) * math.sin(dlat/2) + 
             math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * 
             math.sin(dlon/2) * math.sin(dlon/2))
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        return R * c
        
    def _create_fused_contact(self, sensor_group):
        """Create fused contact from sensor group"""
        # Calculate weighted average position
        total_weight = sum(s.confidence for s in sensor_group)
        if total_weight == 0:
            return None
            
        avg_lat = sum(s.latitude * s.confidence for s in sensor_group if s.latitude) / total_weight
        avg_lon = sum(s.longitude * s.confidence for s in sensor_group if s.longitude) / total_weight
        
        # Calculate threat score (weighted average of anomaly scores)
        threat_score = sum(s.anomaly_score * s.confidence for s in sensor_group) / total_weight
        
        # Determine dominant threat type
        threat_types = [s.threat_type for s in sensor_group if s.threat_type]
        threat_type = max(set(threat_types), key=threat_types.count) if threat_types else None
        
        # Overall confidence
        confidence = min(1.0, total_weight / len(sensor_group))
        
        # Create contact
        contact = FusedContact(
            latitude=avg_lat,
            longitude=avg_lon,
            threat_score=threat_score,
            threat_type=threat_type,
            confidence=confidence,
            sensor_count=len(sensor_group),
            contributing_sensors=[
                {"sensor_id": s.sensor_id, "sensor_type": s.sensor_type, "confidence": s.confidence}
                for s in sensor_group
            ],
            explainability_data=self._generate_xai_metadata(sensor_group)
        )
        
        self.db.add(contact)
        self.db.commit()
        return contact
        
    def _generate_xai_metadata(self, sensor_group):
        """Generate explainability metadata for XAI"""
        xai_data = {
            "fusion_timestamp": datetime.utcnow().isoformat(),
            "sensor_contributions": [],
            "spectrogram_refs": []
        }
        
        for sensor in sensor_group:
            contribution = {
                "sensor_id": sensor.sensor_id,
                "sensor_type": sensor.sensor_type,
                "weight": sensor.confidence,
                "anomaly_score": sensor.anomaly_score
            }
            
            # Generate spectrogram for acoustic sensors
            if sensor.sensor_type == "hydrophone" and sensor.raw_data:
                spec_ref = self._generate_spectrogram_placeholder(sensor)
                if spec_ref:
                    contribution["spectrogram_ref"] = spec_ref
                    xai_data["spectrogram_refs"].append(spec_ref)
                    
            xai_data["sensor_contributions"].append(contribution)
            
        return xai_data
        
    def _generate_spectrogram_placeholder(self, sensor_data):
        """Generate placeholder spectrogram for XAI analysis"""
        if not MATPLOTLIB_AVAILABLE:
            return {"error": "matplotlib not available", "placeholder": True}
            
        try:
            # Placeholder: generate synthetic spectrogram
            # In production, use real audio data from sensor_data.raw_data
            duration = 2.0  # seconds
            sample_rate = 44100
            t = np.linspace(0, duration, int(sample_rate * duration))
            
            # Synthetic signal with anomaly signature
            signal = np.sin(2 * np.pi * 440 * t)  # Base frequency
            if sensor_data.anomaly_score > 0.5:
                # Add high-frequency component for anomalies
                signal += 0.5 * np.sin(2 * np.pi * 2000 * t)
                
            # Generate spectrogram
            plt.figure(figsize=(8, 4))
            plt.specgram(signal, Fs=sample_rate, cmap='viridis')
            plt.title(f'Spectrogram - {sensor_data.sensor_id}')
            plt.ylabel('Frequency (Hz)')
            plt.xlabel('Time (s)')
            plt.colorbar(label='Power/Frequency (dB/Hz)')
            
            # Save for XAI analysis
            spec_filename = f"spec_{sensor_data.sensor_id}_{int(time.time())}.png"
            plt.savefig(spec_filename, dpi=100, bbox_inches='tight')
            plt.close()
            
            return {
                "filename": spec_filename,
                "dimensions": "64x128",  # For Grad-CAM
                "format": "spectrogram",
                "generated_at": datetime.utcnow().isoformat()
            }
            
        except Exception as e:
            return {"error": str(e), "placeholder": True}


class ThreatPredictor:
    """Simple predictive threat intelligence using exponential smoothing"""
    
    def __init__(self, db_session):
        self.db = db_session
        self.alpha = 0.3  # Smoothing factor
        
    def predict_threat_probability(self, horizon_seconds: int = 3600):
        """Predict threat probability for next hour"""
        # Get recent threat history
        lookback_hours = 24
        cutoff_time = datetime.utcnow() - timedelta(hours=lookback_hours)
        
        recent_contacts = self.db.query(FusedContact).filter(
            FusedContact.timestamp >= cutoff_time
        ).order_by(FusedContact.timestamp.asc()).all()
        
        if not recent_contacts:
            return self._create_prediction(0.1, horizon_seconds, "baseline")
            
        # Calculate threat density over time
        threat_scores = [c.threat_score for c in recent_contacts]
        
        # Exponential smoothing
        smoothed_score = threat_scores[0] if threat_scores else 0.0
        for score in threat_scores[1:]:
            smoothed_score = self.alpha * score + (1 - self.alpha) * smoothed_score
            
        # Convert to probability (sigmoid-like)
        threat_probability = 1 / (1 + math.exp(-(smoothed_score - 0.5) * 10))
        
        # Determine threat type trend
        threat_types = [c.threat_type for c in recent_contacts[-10:] if c.threat_type]
        dominant_threat = max(set(threat_types), key=threat_types.count) if threat_types else None
        
        return self._create_prediction(threat_probability, horizon_seconds, dominant_threat)
        
    def _create_prediction(self, probability, horizon_seconds, threat_type):
        """Create and store prediction"""
        prediction = ThreatPrediction(
            prediction_horizon=horizon_seconds,
            threat_probability=probability,
            threat_type=threat_type,
            prediction_data={
                "model": "exponential_smoothing",
                "alpha": self.alpha,
                "generated_at": datetime.utcnow().isoformat()
            }
        )
        
        self.db.add(prediction)
        self.db.commit()
        return prediction


class AlertManager:
    """Alert generation and suppression"""
    
    def __init__(self, db_session):
        self.db = db_session
        self.last_alert_times = {}  # In-memory suppression tracking
        
    def process_contact_for_alerts(self, contact: FusedContact):
        """Generate alerts based on contact threat level"""
        alerts = []
        
        # Threat score thresholds
        if contact.threat_score >= 0.8:
            severity = "critical"
        elif contact.threat_score >= 0.6:
            severity = "high"
        elif contact.threat_score >= 0.4:
            severity = "medium"
        else:
            severity = "low"
            
        # Only alert on medium and above
        if severity in ["medium", "high", "critical"]:
            alert_key = f"{contact.threat_type}_{severity}"
            
            # Check suppression
            if not self._is_suppressed(alert_key):
                alert = self._create_alert(contact, severity)
                alerts.append(alert)
                self.last_alert_times[alert_key] = datetime.utcnow()
                
        return alerts
        
    def _is_suppressed(self, alert_key):
        """Check if alert type is suppressed"""
        if alert_key not in self.last_alert_times:
            return False
            
        last_time = self.last_alert_times[alert_key]
        return (datetime.utcnow() - last_time).total_seconds() < SUPPRESSION_WINDOW
        
    def _create_alert(self, contact: FusedContact, severity: str):
        """Create alert record"""
        message = (
            f"{severity.upper()} threat detected: {contact.threat_type} "
            f"at {contact.latitude:.4f}, {contact.longitude:.4f} "
            f"(confidence: {contact.confidence:.2f}, score: {contact.threat_score:.2f})"
        )
        
        alert = Alert(
            alert_type=contact.threat_type or "unknown",
            severity=severity,
            message=message,
            contact_id=contact.id
        )
        
        self.db.add(alert)
        self.db.commit()
        return alert
        
    async def send_alert_notifications(self, alert: Alert):
        """Send alert via configured channels"""
        tasks = []
        
        if WEBHOOK_URL and HTTPX_AVAILABLE:
            tasks.append(self._send_webhook(alert))
            
        # Email stub
        tasks.append(self._send_email_stub(alert))
        
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
            
    async def _send_webhook(self, alert: Alert):
        """Send webhook notification"""
        try:
            async with httpx.AsyncClient() as client:
                payload = {
                    "alert_id": alert.id,
                    "timestamp": alert.timestamp.isoformat(),
                    "severity": alert.severity,
                    "message": alert.message,
                    "alert_type": alert.alert_type
                }
                
                response = await client.post(
                    WEBHOOK_URL,
                    json=payload,
                    timeout=10.0
                )
                
                if response.status_code == 200:
                    alert.webhook_sent = True
                    self.db.commit()
                    
        except Exception as e:
            print(f"Webhook failed: {e}")
            
    async def _send_email_stub(self, alert: Alert):
        """Email notification stub"""
        # In production: integrate with email service (SendGrid, SES, etc.)
        print(f"EMAIL ALERT: {alert.severity} - {alert.message}")
        alert.email_sent = True
        self.db.commit()


# -----------------------------
# Background Processing
# -----------------------------
class BackgroundProcessor:
    """Background task coordinator"""
    
    def __init__(self):
        self.running = False
        
    async def start(self):
        """Start background processing"""
        self.running = True
        await asyncio.gather(
            self._fusion_worker(),
            self._prediction_worker(),
            self._alert_worker()
        )
        
    async def stop(self):
        """Stop background processing"""
        self.running = False
        
    async def _fusion_worker(self):
        """Process sensor fusion periodically"""
        while self.running:
            try:
                db = SessionLocal()
                fusion_engine = SensorFusionEngine(db)
                
                contacts = fusion_engine.fuse_recent_data()
                print(f"Fusion cycle: {len(contacts)} contacts created")
                
                db.close()
                
            except Exception as e:
                print(f"Fusion worker error: {e}")
                
            await asyncio.sleep(5)  # Run every 5 seconds
            
    async def _prediction_worker(self):
        """Generate threat predictions periodically"""
        while self.running:
            try:
                db = SessionLocal()
                predictor = ThreatPredictor(db)
                
                prediction = predictor.predict_threat_probability()
                print(f"Threat prediction: {prediction.threat_probability:.3f} for {prediction.threat_type}")
                
                db.close()
                
            except Exception as e:
                print(f"Prediction worker error: {e}")
                
            await asyncio.sleep(60)  # Run every minute
            
    async def _alert_worker(self):
        """Process alerts periodically"""
        while self.running:
            try:
                db = SessionLocal()
                alert_manager = AlertManager(db)
                
                # Get unprocessed contacts
                recent_contacts = db.query(FusedContact).filter(
                    FusedContact.timestamp >= datetime.utcnow() - timedelta(minutes=5)
                ).all()
                
                for contact in recent_contacts:
                    alerts = alert_manager.process_contact_for_alerts(contact)
                    for alert in alerts:
                        await alert_manager.send_alert_notifications(alert)
                        
                db.close()
                
            except Exception as e:
                print(f"Alert worker error: {e}")
                
            await asyncio.sleep(10)  # Run every 10 seconds


# -----------------------------
# FastAPI Application
# -----------------------------
app = FastAPI(
    title="UDA Prototype API",
    description="Underwater Domain Awareness - Sensor Fusion & Threat Intelligence",
    version="1.0.0"
)

# Global background processor
background_processor = BackgroundProcessor()


@app.on_event("startup")
async def startup_event():
    """Start background processing on startup"""
    asyncio.create_task(background_processor.start())


@app.on_event("shutdown")
async def shutdown_event():
    """Stop background processing on shutdown"""
    await background_processor.stop()


@app.post("/api/v1/sensors/hydrophone", response_model=dict)
async def ingest_hydrophone_data(data: SensorDataInput, background_tasks: BackgroundTasks):
    """Ingest hydrophone sensor data"""
    return await _ingest_sensor_data(data, background_tasks)


@app.post("/api/v1/sensors/sonar", response_model=dict)
async def ingest_sonar_data(data: SensorDataInput, background_tasks: BackgroundTasks):
    """Ingest sonar sensor data"""
    return await _ingest_sensor_data(data, background_tasks)


@app.post("/api/v1/sensors/ais", response_model=dict)
async def ingest_ais_data(data: SensorDataInput, background_tasks: BackgroundTasks):
    """Ingest AIS sensor data"""
    return await _ingest_sensor_data(data, background_tasks)


async def _ingest_sensor_data(data: SensorDataInput, background_tasks: BackgroundTasks):
    """Common sensor data ingestion logic"""
    db = SessionLocal()
    
    try:
        # Validate sensor data
        if data.sensor_type not in ["hydrophone", "sonar", "ais"]:
            raise HTTPException(status_code=400, detail="Invalid sensor type")
            
        # Create sensor record
        sensor_record = SensorData(
            sensor_type=data.sensor_type,
            sensor_id=data.sensor_id,
            latitude=data.latitude,
            longitude=data.longitude,
            confidence=data.confidence,
            anomaly_score=data.anomaly_score,
            threat_type=data.threat_type,
            raw_data=data.raw_data
        )
        
        db.add(sensor_record)
        db.commit()
        
        # Trigger immediate processing for high-confidence anomalies
        if data.anomaly_score >= 0.8:
            background_tasks.add_task(_process_high_priority_contact, sensor_record.id)
            
        return {
            "status": "ingested",
            "sensor_id": data.sensor_id,
            "record_id": sensor_record.id,
            "timestamp": sensor_record.timestamp.isoformat()
        }
        
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        db.close()


async def _process_high_priority_contact(sensor_record_id: int):
    """Process high-priority contact immediately"""
    db = SessionLocal()
    
    try:
        fusion_engine = SensorFusionEngine(db)
        contacts = fusion_engine.fuse_recent_data(time_window_seconds=30)
        
        alert_manager = AlertManager(db)
        for contact in contacts:
            alerts = alert_manager.process_contact_for_alerts(contact)
            for alert in alerts:
                await alert_manager.send_alert_notifications(alert)
                
    except Exception as e:
        print(f"High priority processing error: {e}")
    finally:
        db.close()


@app.get("/api/v1/contacts", response_model=List[ContactResponse])
async def get_contacts(limit: int = 100, hours: int = 24):
    """Get recent fused contacts"""
    db = SessionLocal()
    
    try:
        cutoff_time = datetime.utcnow() - timedelta(hours=hours)
        contacts = db.query(FusedContact).filter(
            FusedContact.timestamp >= cutoff_time
        ).order_by(FusedContact.timestamp.desc()).limit(limit).all()
        
        return [
            ContactResponse(
                id=c.id,
                timestamp=c.timestamp,
                latitude=c.latitude,
                longitude=c.longitude,
                threat_score=c.threat_score,
                threat_type=c.threat_type,
                confidence=c.confidence,
                sensor_count=c.sensor_count
            )
            for c in contacts
        ]
        
    finally:
        db.close()


@app.get("/api/v1/alerts", response_model=List[AlertResponse])
async def get_alerts(limit: int = 50, hours: int = 24):
    """Get recent alerts"""
    db = SessionLocal()
    
    try:
        cutoff_time = datetime.utcnow() - timedelta(hours=hours)
        alerts = db.query(Alert).filter(
            Alert.timestamp >= cutoff_time
        ).order_by(Alert.timestamp.desc()).limit(limit).all()
        
        return [
            AlertResponse(
                id=a.id,
                timestamp=a.timestamp,
                alert_type=a.alert_type,
                severity=a.severity,
                message=a.message,
                suppressed=a.suppressed
            )
            for a in alerts
        ]
        
    finally:
        db.close()


@app.get("/api/v1/predictions")
async def get_threat_predictions(limit: int = 10):
    """Get recent threat predictions"""
    db = SessionLocal()
    
    try:
        predictions = db.query(ThreatPrediction).order_by(
            ThreatPrediction.timestamp.desc()
        ).limit(limit).all()
        
        return [
            {
                "id": p.id,
                "timestamp": p.timestamp.isoformat(),
                "horizon_seconds": p.prediction_horizon,
                "threat_probability": p.threat_probability,
                "threat_type": p.threat_type,
                "model_version": p.model_version
            }
            for p in predictions
        ]
        
    finally:
        db.close()


@app.get("/api/v1/health")
async def health_check():
    """API health check"""
    db = SessionLocal()
    
    try:
        # Check database connectivity
        sensor_count = db.query(SensorData).count()
        contact_count = db.query(FusedContact).count()
        alert_count = db.query(Alert).count()
        
        return {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "database": "connected",
            "counts": {
                "sensors": sensor_count,
                "contacts": contact_count,
                "alerts": alert_count
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Database error: {e}")
    finally:
        db.close()


# -----------------------------
# Streamlit Dashboard
# -----------------------------
def run_streamlit_dashboard():
    """Run Streamlit geospatial dashboard"""
    try:
        import streamlit as st
        import folium
        from streamlit_folium import folium_static
        import pandas as pd
    except ImportError:
        print("Streamlit dependencies not available. Install: streamlit folium streamlit_folium pandas")
        return
        
    st.set_page_config(
        page_title="UDA Dashboard",
        page_icon="🌊",
        layout="wide"
    )
    
    st.title("🌊 Underwater Domain Awareness Dashboard")
    
    # Sidebar controls
    st.sidebar.header("Controls")
    hours_back = st.sidebar.slider("Hours to display", 1, 72, 24)
    auto_refresh = st.sidebar.checkbox("Auto-refresh (30s)", value=True)
    
    if auto_refresh:
        time.sleep(30)
        st.experimental_rerun()
    
    # Load data
    db = SessionLocal()
    
    try:
        # Get recent contacts
        cutoff_time = datetime.utcnow() - timedelta(hours=hours_back)
        contacts = db.query(FusedContact).filter(
            FusedContact.timestamp >= cutoff_time
        ).order_by(FusedContact.timestamp.desc()).all()
        
        # Get recent alerts
        alerts = db.query(Alert).filter(
            Alert.timestamp >= cutoff_time
        ).order_by(Alert.timestamp.desc()).limit(50).all()
        
        # Get latest predictions
        predictions = db.query(ThreatPrediction).order_by(
            ThreatPrediction.timestamp.desc()
        ).limit(5).all()
        
    finally:
        db.close()
    
    # Main dashboard layout
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.subheader("🗺️ Threat Map")
        
        # Create map
        if contacts:
            # Center on average of contacts
            center_lat = sum(c.latitude for c in contacts) / len(contacts)
            center_lon = sum(c.longitude for c in contacts) / len(contacts)
        else:
            # Default to North Atlantic
            center_lat, center_lon = 50.0, -30.0
            
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=8,
            tiles='OpenStreetMap'
        )
        
        # Add contacts to map
        for contact in contacts:
            # Color by threat score
            if contact.threat_score >= 0.8:
                color = 'red'
                icon = 'exclamation-triangle'
            elif contact.threat_score >= 0.6:
                color = 'orange' 
                icon = 'warning'
            elif contact.threat_score >= 0.4:
                color = 'yellow'
                icon = 'info'
            else:
                color = 'green'
                icon = 'ok'
                
            popup_text = f"""
            <b>Contact {contact.id}</b><br>
            Time: {contact.timestamp.strftime('%H:%M:%S')}<br>
            Threat: {contact.threat_type or 'Unknown'}<br>
            Score: {contact.threat_score:.2f}<br>
            Confidence: {contact.confidence:.2f}<br>
            Sensors: {contact.sensor_count}
            """
            
            folium.Marker(
                [contact.latitude, contact.longitude],
                popup=folium.Popup(popup_text, max_width=300),
                icon=folium.Icon(color=color, icon=icon)
            ).add_to(m)
            
        folium_static(m, width=700, height=500)
        
    with col2:
        st.subheader("🚨 Recent Alerts")
        
        if alerts:
            for alert in alerts[:10]:
                severity_emoji = {
                    'critical': '🔴',
                    'high': '🟠', 
                    'medium': '🟡',
                    'low': '🟢'
                }.get(alert.severity, '⚪')
                
                with st.expander(f"{severity_emoji} {alert.alert_type} ({alert.severity})"):
                    st.write(f"**Time:** {alert.timestamp.strftime('%H:%M:%S')}")
                    st.write(f"**Message:** {alert.message}")
                    st.write(f"**Suppressed:** {alert.suppressed}")
        else:
            st.info("No recent alerts")
            
    with col3:
        st.subheader("📊 Threat Intelligence")
        
        if predictions:
            latest = predictions[0]
            st.metric(
                "Threat Probability",
                f"{latest.threat_probability:.1%}",
                delta=None
            )
            
            if latest.threat_type:
                st.write(f"**Dominant Threat:** {latest.threat_type}")
                
            st.write(f"**Model:** {latest.model_version}")
            st.write(f"**Updated:** {latest.timestamp.strftime('%H:%M:%S')}")
            
        # Statistics
        st.subheader("📈 Statistics")
        
        if contacts:
            # Threat score distribution
            threat_scores = [c.threat_score for c in contacts]
            avg_threat = sum(threat_scores) / len(threat_scores)
            
            st.metric("Avg Threat Score", f"{avg_threat:.2f}")
            st.metric("Total Contacts", len(contacts))
            st.metric("High Threat (>0.6)", len([c for c in contacts if c.threat_score > 0.6]))
            
        # Contact timeline
        st.subheader("📅 Contact Timeline")
        
        if contacts:
            # Create timeline data
            timeline_data = []
            for contact in contacts:
                timeline_data.append({
                    'Time': contact.timestamp,
                    'Threat Score': contact.threat_score,
                    'Type': contact.threat_type or 'Unknown'
                })
                
            df = pd.DataFrame(timeline_data)
            
            if not df.empty:
                st.line_chart(df.set_index('Time')['Threat Score'])
    
    # Footer
    st.markdown("---")
    st.markdown("💡 **UDA Prototype Dashboard** - Real-time underwater domain awareness")
    st.markdown(f"🕐 Last updated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}")


# -----------------------------
# Main Execution
# -----------------------------
if __name__ == "__main__":
    import sys
    
    # Check if running as Streamlit dashboard
    if len(sys.argv) > 1 and sys.argv[1] == "--dashboard":
        run_streamlit_dashboard()
    else:
        # Print startup information
        print("""🌊 UDA Prototype Starting...
        
📡 API Endpoints:
- POST /api/v1/sensors/hydrophone
- POST /api/v1/sensors/sonar  
- POST /api/v1/sensors/ais
- GET  /api/v1/contacts
- GET  /api/v1/alerts
- GET  /api/v1/predictions
- GET  /api/v1/health

🚀 To start:
uvicorn uda_prototype:app --reload --port 9000

📊 Dashboard:
streamlit run uda_prototype.py -- --dashboard

💾 Database: {DB_PATH}
⚡ Fusion window: {FUSION_TIME_WINDOW}s
🔔 Alert suppression: {SUPPRESSION_WINDOW}s
        """)
        
        # Test database connection
        try:
            db = SessionLocal()
            sensor_count = db.query(SensorData).count()
            print(f"✅ Database connected - {sensor_count} sensor records")
            db.close()
        except Exception as e:
            print(f"❌ Database error: {e}")