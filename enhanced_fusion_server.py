#!/usr/bin/env python3
"""
Enhanced Maritime Security Fusion Server

Central coordination server with multi-sensor fusion, predictive threat intelligence,
explainable AI integration, and comprehensive alerting system.

Usage:
    python enhanced_fusion_server.py --config config/multisensor.yaml
"""

import argparse
import asyncio
import logging
import sqlite3
import time
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import yaml
import websockets
import smtplib
import requests
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Dict, List, Any, Optional
import joblib
from dataclasses import dataclass
from collections import defaultdict, deque
import threading

@dataclass
class FusedEvent:
    """Represents a fused event from multiple sensors"""
    event_id: str
    timestamp: datetime
    event_type: str
    confidence: float
    location: tuple
    contributing_sensors: List[str]
    raw_data: dict
    threat_score: float = 0.0

@dataclass 
class AlertNotification:
    """Alert notification structure"""
    alert_id: str
    timestamp: datetime
    event: FusedEvent
    message: str
    severity: str
    channels: List[str]

class ThreatPredictor:
    """Predictive threat intelligence using machine learning"""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.load_model()
    
    def load_model(self):
        """Load the trained threat prediction model"""
        try:
            if Path(self.model_path).exists():
                logging.info(f"Loading threat predictor from {self.model_path}")
                model_data = joblib.load(self.model_path)
                
                self.model = model_data['model']
                self.scaler = model_data['scaler']
                self.feature_names = model_data['feature_names']
                
                logging.info("✅ Threat predictor loaded successfully")
            else:
                logging.warning(f"Threat predictor model not found: {self.model_path}")
                
        except Exception as e:
            logging.error(f"Error loading threat predictor: {e}")
    
    def predict_threat_probability(self, environmental_features: dict) -> float:
        """Predict threat probability based on environmental features"""
        try:
            if self.model is None:
                return 0.5  # Default neutral probability
            
            # Extract features in the correct order
            features = []
            for feature_name in self.feature_names:
                features.append(environmental_features.get(feature_name, 0.0))
            
            # Prepare features for prediction
            features_array = np.array(features).reshape(1, -1)
            features_scaled = self.scaler.transform(features_array)
            
            # Get probability
            threat_prob = self.model.predict_proba(features_scaled)[0, 1]
            
            return float(threat_prob)
            
        except Exception as e:
            logging.error(f"Error predicting threat probability: {e}")
            return 0.5

class ExplainableAI:
    """Explainable AI integration for maritime security"""
    
    def __init__(self, config: dict):
        self.config = config
        self.gradcam_config = config.get('gradcam', {})
        self.shap_config = config.get('shap', {})
        
    def generate_gradcam_explanation(self, spectrogram: np.ndarray, model_prediction: dict) -> dict:
        """Generate Grad-CAM explanation for acoustic detection"""
        try:
            # Mock Grad-CAM implementation (would require actual model integration)
            explanation = {
                'method': 'grad_cam',
                'target_layer': self.gradcam_config.get('layer_name', 'conv2d_2'),
                'image_size': self.gradcam_config.get('image_size', [64, 128]),
                'heatmap': {
                    'frequency_importance': {
                        'low_freq': 0.3,
                        'mid_freq': 0.8,  # High importance in mid frequencies
                        'high_freq': 0.2
                    },
                    'temporal_importance': {
                        'start': 0.1,
                        'middle': 0.9,  # Peak importance in middle
                        'end': 0.3
                    }
                },
                'interpretation': self._interpret_gradcam_results(model_prediction)
            }
            
            return explanation
            
        except Exception as e:
            logging.error(f"Error generating Grad-CAM explanation: {e}")
            return {}
    
    def generate_shap_explanation(self, features: dict, model_prediction: dict) -> dict:
        """Generate SHAP explanation for feature importance"""
        try:
            # Mock SHAP implementation
            explanation = {
                'method': 'shap',
                'background_samples': self.shap_config.get('background_samples', 50),
                'feature_importance': {
                    'acoustic_energy': 0.25,
                    'frequency_spread': 0.20,
                    'temporal_pattern': 0.18,
                    'ambient_noise_ratio': 0.15,
                    'harmonic_content': 0.12,
                    'spectral_centroid': 0.10
                },
                'interpretation': self._interpret_shap_results(features, model_prediction)
            }
            
            return explanation
            
        except Exception as e:
            logging.error(f"Error generating SHAP explanation: {e}")
            return {}
    
    def _interpret_gradcam_results(self, prediction: dict) -> str:
        """Generate human-readable interpretation of Grad-CAM results"""
        threat_type = prediction.get('threat_type', 'unknown')
        confidence = prediction.get('confidence', 0.0)
        
        if threat_type == 'submarine':
            return f"Model focused on low-frequency engine signatures (confidence: {confidence:.1%})"
        elif threat_type == 'explosion':
            return f"Model detected broad-spectrum energy burst pattern (confidence: {confidence:.1%})"
        elif threat_type == 'drone':
            return f"Model identified high-frequency propeller signatures (confidence: {confidence:.1%})"
        else:
            return f"Model analysis of {threat_type} detection (confidence: {confidence:.1%})"
    
    def _interpret_shap_results(self, features: dict, prediction: dict) -> str:
        """Generate human-readable interpretation of SHAP results"""
        return "Feature importance analysis shows acoustic energy and frequency patterns as primary indicators"

class AlertingSystem:
    """Comprehensive alerting system with multiple notification channels"""
    
    def __init__(self, config: dict):
        self.config = config
        self.enabled = config.get('enabled', True)
        self.webhook_config = config.get('webhook', {})
        self.email_config = config.get('email', {})
        self.sms_config = config.get('sms', {})
        self.filtering_config = config.get('filtering', {})
        
        # Rate limiting
        self.alert_history = deque(maxlen=1000)
        self.last_alert_times = defaultdict(float)
        
    async def send_alert(self, event: FusedEvent, explanation: dict = None):
        """Send alert through configured channels"""
        try:
            if not self.enabled:
                return
            
            # Check if alert should be sent (filtering)
            if not self._should_send_alert(event):
                return
            
            # Create alert notification
            alert = AlertNotification(
                alert_id=f"alert_{int(time.time())}_{event.event_id}",
                timestamp=datetime.now(),
                event=event,
                message=self._format_alert_message(event, explanation),
                severity=self._determine_severity(event),
                channels=[]
            )
            
            # Send through configured channels
            tasks = []
            
            if self.webhook_config.get('enabled', False):
                tasks.append(self._send_webhook_alert(alert))
                alert.channels.append('webhook')
            
            if self.email_config.get('enabled', False):
                tasks.append(self._send_email_alert(alert))
                alert.channels.append('email')
            
            if self.sms_config.get('enabled', False):
                tasks.append(self._send_sms_alert(alert))
                alert.channels.append('sms')
            
            # Execute all notifications concurrently
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
                logging.info(f"🚨 Alert sent via {', '.join(alert.channels)}: {alert.alert_id}")
            
            # Record alert for rate limiting
            self._record_alert(alert)
            
        except Exception as e:
            logging.error(f"Error sending alert: {e}")
    
    def _should_send_alert(self, event: FusedEvent) -> bool:
        """Check if alert should be sent based on filtering rules"""
        
        # Minimum confidence check
        min_confidence = self.filtering_config.get('min_confidence', 0.7)
        if event.confidence < min_confidence:
            return False
        
        # Rate limiting check
        rate_limit = self.filtering_config.get('rate_limit_seconds', 300)
        event_key = f"{event.event_type}_{event.location}"
        last_alert_time = self.last_alert_times.get(event_key, 0)
        
        if time.time() - last_alert_time < rate_limit:
            return False
        
        # Maximum alerts per hour check
        max_per_hour = self.filtering_config.get('max_alerts_per_hour', 20)
        recent_alerts = [a for a in self.alert_history 
                        if a.timestamp > datetime.now() - timedelta(hours=1)]
        
        if len(recent_alerts) >= max_per_hour:
            return False
        
        return True
    
    def _format_alert_message(self, event: FusedEvent, explanation: dict = None) -> str:
        """Format alert message with event details"""
        message = f"MARITIME SECURITY ALERT\n"
        message += f"Event: {event.event_type.upper()}\n"
        message += f"Confidence: {event.confidence:.1%}\n"
        message += f"Location: {event.location}\n"
        message += f"Time: {event.timestamp.strftime('%Y-%m-%d %H:%M:%S')}\n"
        message += f"Sensors: {', '.join(event.contributing_sensors)}\n"
        
        if event.threat_score > 0:
            message += f"Threat Score: {event.threat_score:.2f}\n"
        
        if explanation:
            message += f"\nAI Explanation: {explanation.get('interpretation', 'Analysis available')}"
        
        return message
    
    def _determine_severity(self, event: FusedEvent) -> str:
        """Determine alert severity based on event characteristics"""
        if event.threat_score > 0.8 or event.confidence > 0.9:
            return 'critical'
        elif event.threat_score > 0.6 or event.confidence > 0.8:
            return 'high'
        elif event.threat_score > 0.4 or event.confidence > 0.6:
            return 'medium'
        else:
            return 'low'
    
    async def _send_webhook_alert(self, alert: AlertNotification):
        """Send alert via webhook"""
        try:
            webhook_url = self.webhook_config.get('url')
            if not webhook_url:
                return
            
            payload = {
                'alert_id': alert.alert_id,
                'timestamp': alert.timestamp.isoformat(),
                'event_type': alert.event.event_type,
                'confidence': alert.event.confidence,
                'location': alert.event.location,
                'severity': alert.severity,
                'message': alert.message
            }
            
            headers = self.webhook_config.get('headers', {})
            timeout = self.webhook_config.get('timeout_seconds', 10)
            
            # Substitute environment variables in headers
            for key, value in headers.items():
                if isinstance(value, str) and '${' in value:
                    # Simple environment variable substitution
                    import re
                    env_vars = re.findall(r'\$\{([^}]+)\}', value)
                    for env_var in env_vars:
                        env_value = os.getenv(env_var, '')
                        value = value.replace(f'${{{env_var}}}', env_value)
                    headers[key] = value
            
            async with asyncio.timeout(timeout):
                # Use requests in a thread pool for HTTP calls
                response = await asyncio.get_event_loop().run_in_executor(
                    None, 
                    lambda: requests.post(webhook_url, json=payload, headers=headers, timeout=timeout)
                )
                
                if response.status_code == 200:
                    logging.info(f"✅ Webhook alert sent successfully")
                else:
                    logging.warning(f"⚠️ Webhook alert failed: {response.status_code}")
                    
        except Exception as e:
            logging.error(f"Error sending webhook alert: {e}")
    
    async def _send_email_alert(self, alert: AlertNotification):
        """Send alert via email"""
        try:
            # Get email configuration
            smtp_host = self.email_config.get('smtp_host')
            smtp_port = self.email_config.get('smtp_port', 587)
            from_email = self.email_config.get('from')
            recipients = self.email_config.get('recipients', [])
            
            # Get credentials from environment variables
            user_env = self.email_config.get('user_env_var')
            pass_env = self.email_config.get('pass_env_var')
            
            username = os.getenv(user_env) if user_env else None
            password = os.getenv(pass_env) if pass_env else None
            
            if not all([smtp_host, from_email, recipients, username, password]):
                logging.warning("Email configuration incomplete, skipping email alert")
                return
            
            # Create message
            subject_template = self.email_config.get('subject_template', 
                                                   '[MARITIME ALERT] {threat_type} detected at {location}')
            subject = subject_template.format(
                threat_type=alert.event.event_type,
                location=alert.event.location
            )
            
            msg = MIMEMultipart()
            msg['From'] = from_email
            msg['To'] = ', '.join(recipients)
            msg['Subject'] = subject
            
            body = alert.message
            msg.attach(MIMEText(body, 'plain'))
            
            # Send email in thread pool
            def send_email():
                server = smtplib.SMTP(smtp_host, smtp_port)
                if self.email_config.get('use_tls', True):
                    server.starttls()
                server.login(username, password)
                server.send_message(msg)
                server.quit()
            
            await asyncio.get_event_loop().run_in_executor(None, send_email)
            logging.info(f"✅ Email alert sent to {len(recipients)} recipients")
            
        except Exception as e:
            logging.error(f"Error sending email alert: {e}")
    
    async def _send_sms_alert(self, alert: AlertNotification):
        """Send alert via SMS (Twilio)"""
        try:
            # SMS implementation would require Twilio client
            logging.info("📱 SMS alert (mock implementation)")
            
        except Exception as e:
            logging.error(f"Error sending SMS alert: {e}")
    
    def _record_alert(self, alert: AlertNotification):
        """Record alert for rate limiting and history"""
        self.alert_history.append(alert)
        event_key = f"{alert.event.event_type}_{alert.event.location}"
        self.last_alert_times[event_key] = time.time()

class EnhancedFusionServer:
    """Enhanced maritime security fusion server"""
    
    def __init__(self, config: dict):
        self.config = config
        self.server_config = config.get('fusion_server', {})
        
        # Initialize database
        self.db_path = self.server_config.get('database', 'data/events.db')
        self.init_database()
        
        # Initialize components
        self.threat_predictor = None
        self.explainable_ai = None
        self.alerting_system = None
        
        # Event fusion parameters
        self.fusion_window = self.server_config.get('fusion_window_seconds', 10)
        self.min_agreement = self.server_config.get('min_agreement', 2)
        
        # Event storage
        self.recent_events = deque(maxlen=1000)
        self.event_counter = 0
        
        logging.info(f"Enhanced Fusion Server initialized with database: {self.db_path}")
    
    def init_database(self):
        """Initialize SQLite database for events"""
        try:
            os.makedirs(Path(self.db_path).parent, exist_ok=True)
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT UNIQUE,
                    timestamp DATETIME,
                    event_type TEXT,
                    confidence REAL,
                    location_lat REAL,
                    location_lon REAL,
                    location_depth REAL,
                    contributing_sensors TEXT,
                    raw_data TEXT,
                    threat_score REAL,
                    processed BOOLEAN DEFAULT FALSE
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_id TEXT UNIQUE,
                    event_id TEXT,
                    timestamp DATETIME,
                    severity TEXT,
                    message TEXT,
                    channels TEXT,
                    FOREIGN KEY (event_id) REFERENCES events (event_id)
                )
            ''')
            
            conn.commit()
            conn.close()
            
            logging.info(f"✅ Database initialized: {self.db_path}")
            
        except Exception as e:
            logging.error(f"Error initializing database: {e}")
    
    async def initialize_components(self):
        """Initialize all fusion server components"""
        try:
            # Initialize threat predictor
            model_path = self.server_config.get('predictive_model', 'models/threat_predictor.joblib')
            self.threat_predictor = ThreatPredictor(model_path)
            
            # Initialize explainable AI
            xai_config = self.config.get('xai', {})
            self.explainable_ai = ExplainableAI(xai_config)
            
            # Initialize alerting system
            alerting_config = self.config.get('alerting', {})
            self.alerting_system = AlertingSystem(alerting_config)
            
            logging.info("✅ All fusion server components initialized")
            
        except Exception as e:
            logging.error(f"Error initializing components: {e}")
            raise
    
    async def process_sensor_data(self, sensor_data: dict):
        """Process incoming sensor data and perform fusion"""
        try:
            # Create event from sensor data
            event = FusedEvent(
                event_id=f"event_{self.event_counter:06d}",
                timestamp=datetime.now(),
                event_type=sensor_data.get('detection_type', 'unknown'),
                confidence=sensor_data.get('confidence', 0.0),
                location=tuple(sensor_data.get('location', [0.0, 0.0, 0.0])),
                contributing_sensors=[sensor_data.get('sensor_id', 'unknown')],
                raw_data=sensor_data
            )
            
            self.event_counter += 1
            
            # Add to recent events for fusion
            self.recent_events.append(event)
            
            # Attempt fusion with recent events
            fused_event = await self._attempt_fusion(event)
            
            if fused_event:
                # Process fused event
                await self._process_fused_event(fused_event)
            
        except Exception as e:
            logging.error(f"Error processing sensor data: {e}")
    
    async def _attempt_fusion(self, new_event: FusedEvent) -> Optional[FusedEvent]:
        """Attempt to fuse new event with recent events"""
        try:
            # Find events within fusion window
            current_time = datetime.now()
            window_start = current_time - timedelta(seconds=self.fusion_window)
            
            recent_events = [
                e for e in self.recent_events 
                if e.timestamp >= window_start and e.event_type == new_event.event_type
            ]
            
            if len(recent_events) < self.min_agreement:
                return None  # Not enough agreement
            
            # Perform fusion
            fused_event = FusedEvent(
                event_id=f"fused_{int(time.time())}",
                timestamp=current_time,
                event_type=new_event.event_type,
                confidence=np.mean([e.confidence for e in recent_events]),
                location=tuple(np.mean([list(e.location) for e in recent_events], axis=0)),
                contributing_sensors=list(set(sum([e.contributing_sensors for e in recent_events], []))),
                raw_data={'fusion_method': 'temporal_agreement', 'source_events': [e.event_id for e in recent_events]}
            )
            
            logging.info(f"🔗 Fused event: {fused_event.event_id} from {len(recent_events)} sensors")
            
            return fused_event
            
        except Exception as e:
            logging.error(f"Error attempting fusion: {e}")
            return None
    
    async def _process_fused_event(self, event: FusedEvent):
        """Process a fused event through the full pipeline"""
        try:
            # Predict threat probability
            if self.threat_predictor:
                environmental_features = self._extract_environmental_features(event)
                threat_prob = self.threat_predictor.predict_threat_probability(environmental_features)
                event.threat_score = threat_prob
                
                logging.info(f"🤖 Threat prediction: {threat_prob:.3f} for {event.event_id}")
            
            # Generate AI explanation
            explanation = {}
            if self.explainable_ai:
                # Mock explanation generation
                explanation = self.explainable_ai.generate_shap_explanation(
                    features={'acoustic_energy': 0.8, 'frequency_spread': 0.6},
                    model_prediction={'threat_type': event.event_type, 'confidence': event.confidence}
                )
            
            # Save to database
            self._save_event_to_database(event)
            
            # Send alerts if needed
            if event.confidence > 0.7 or event.threat_score > 0.6:
                await self.alerting_system.send_alert(event, explanation)
            
            logging.info(f"✅ Processed fused event: {event.event_id}")
            
        except Exception as e:
            logging.error(f"Error processing fused event: {e}")
    
    def _extract_environmental_features(self, event: FusedEvent) -> dict:
        """Extract environmental features for threat prediction"""
        current_time = datetime.now()
        
        return {
            'time_of_day': current_time.hour,
            'day_of_week': current_time.weekday(),
            'month': current_time.month,
            'weather_condition': 0,  # Would need real weather data
            'sea_state': 3,          # Would need real sea state data
            'water_temperature': 15,  # Would need real temperature data
            'visibility_km': 10,      # Would need real visibility data
            'vessel_density': 5,      # Would need AIS data
            'commercial_traffic': 0.5,
            'military_presence': 0.1,
            'recent_alerts': 1,
            'threat_history': 0.2,
            'ambient_noise_level': 50,
            'frequency_activity': 0.5,
            'distance_to_port': event.location[0] if event.location else 50,
            'water_depth': abs(event.location[2]) if len(event.location) > 2 else 100,
            'border_proximity': 50
        }
    
    def _save_event_to_database(self, event: FusedEvent):
        """Save event to SQLite database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT OR REPLACE INTO events 
                (event_id, timestamp, event_type, confidence, location_lat, location_lon, 
                 location_depth, contributing_sensors, raw_data, threat_score)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                event.event_id,
                event.timestamp.isoformat(),
                event.event_type,
                event.confidence,
                event.location[0] if len(event.location) > 0 else 0.0,
                event.location[1] if len(event.location) > 1 else 0.0,
                event.location[2] if len(event.location) > 2 else 0.0,
                ','.join(event.contributing_sensors),
                json.dumps(event.raw_data),
                event.threat_score
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logging.error(f"Error saving event to database: {e}")
    
    async def start_server(self):
        """Start the enhanced fusion server"""
        try:
            logging.info("🌊 Starting Enhanced Maritime Security Fusion Server")
            
            # Initialize components
            await self.initialize_components()
            
            # Start WebSocket server
            host = self.server_config.get('host', '0.0.0.0')
            port = self.server_config.get('port', 5001)
            
            logging.info(f"🚀 Fusion server listening on {host}:{port}")
            
            # Start WebSocket server for receiving sensor data
            async def handle_client(websocket, path):
                try:
                    async for message in websocket:
                        data = json.loads(message)
                        await self.process_sensor_data(data)
                except Exception as e:
                    logging.error(f"Error handling client: {e}")
            
            start_server = websockets.serve(handle_client, host, port)
            await start_server
            
            logging.info("✅ Enhanced Fusion Server is operational")
            
            # Keep server running
            await asyncio.Future()  # Run forever
            
        except Exception as e:
            logging.error(f"Error starting fusion server: {e}")
            raise

async def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Enhanced Maritime Security Fusion Server")
    parser.add_argument('--config', type=str, default='config/multisensor.yaml',
                       help='Configuration file path')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    try:
        # Load configuration
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        
        # Create and start fusion server
        fusion_server = EnhancedFusionServer(config)
        await fusion_server.start_server()
        
    except KeyboardInterrupt:
        logging.info("Fusion server stopped by user")
    except Exception as e:
        logging.error(f"Fusion server error: {e}")

if __name__ == "__main__":
    asyncio.run(main())