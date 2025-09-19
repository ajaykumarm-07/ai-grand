# Enhanced Real-time Underwater Acoustic Anomaly Detection System
# Maritime Security Platform with Real-time Processing and Edge Deployment
# Requirements: tensorflow, librosa, numpy, streamlit, plotly

import numpy as np
import librosa
import tensorflow as tf
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime, timedelta
import threading
import queue
import time
import logging
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

# -----------------------------
# Configuration
# -----------------------------
@dataclass
class SystemConfig:
    SR: int = 16000
    DURATION: float = 4.0
    N_MELS: int = 64
    ANOMALY_THRESHOLD: float = 0.7
    ALERT_COOLDOWN: int = 30
    DEFAULT_LAT: float = 40.7128  # New York Harbor
    DEFAULT_LON: float = -74.0060
    SNR_LEVELS: List[float] = None
    
    def __post_init__(self):
        if self.SNR_LEVELS is None:
            self.SNR_LEVELS = [5, 10, 15, 20, 25, 30]

config = SystemConfig()

# -----------------------------
# Enhanced Audio Processing
# -----------------------------
def add_ocean_noise(signal, snr_db):
    """Add realistic ocean noise at specified SNR"""
    signal_power = np.mean(signal ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.randn(len(signal)) * np.sqrt(noise_power)
    return signal + noise

def generate_robust_audio(sound_type, snr_db=None):
    """Generate audio with optional noise for robustness testing"""
    # Import from existing classifier
    try:
        from tensorflow_acoustic_classifier import generate_sound
        audio = generate_sound(sound_type)
    except ImportError:
        # Fallback basic generation
        t = np.linspace(0, config.DURATION, int(config.SR * config.DURATION))
        if sound_type == "ambient_noise":
            audio = 0.05 * np.random.randn(len(t))
        elif sound_type == "drone":
            freq = np.random.choice([1200, 1500, 1800])
            buzz = 0.4 * np.sin(2*np.pi*freq*t)
            mod = 1 + 0.2 * np.sin(2*np.pi*5*t)
            audio = buzz * mod + 0.05 * np.random.randn(len(t))
        else:
            audio = 0.1 * np.random.randn(len(t))
    
    if snr_db is not None:
        audio = add_ocean_noise(audio, snr_db)
    
    return audio / (np.max(np.abs(audio)) + 1e-9)

# -----------------------------
# Event Data Structures
# -----------------------------
@dataclass
class AcousticEvent:
    timestamp: datetime
    event_type: str
    confidence: float
    anomaly_probability: float
    location: Tuple[float, float]
    alert_triggered: bool = False

class EventLogger:
    def __init__(self, max_events=1000):
        self.events: List[AcousticEvent] = []
        self.max_events = max_events
        self.alerts_last_hour = []
    
    def log_event(self, event: AcousticEvent):
        """Log acoustic event with alert management"""
        self.events.append(event)
        
        if event.anomaly_probability > config.ANOMALY_THRESHOLD:
            if self._should_trigger_alert():
                event.alert_triggered = True
                self.alerts_last_hour.append(event.timestamp)
                self._send_alert(event)
        
        if len(self.events) > self.max_events:
            self.events = self.events[-self.max_events:]
        
        # Clean old alerts
        cutoff_time = datetime.now() - timedelta(hours=1)
        self.alerts_last_hour = [t for t in self.alerts_last_hour if t > cutoff_time]
    
    def _should_trigger_alert(self) -> bool:
        """Check alert cooldown and rate limiting"""
        if len(self.alerts_last_hour) >= 50:  # Max 50 alerts per hour
            return False
        
        if self.alerts_last_hour:
            last_alert = max(self.alerts_last_hour)
            if (datetime.now() - last_alert).seconds < config.ALERT_COOLDOWN:
                return False
        return True
    
    def _send_alert(self, event: AcousticEvent):
        """Send alert notification"""
        logging.warning(f"🚨 ANOMALY ALERT: {event.event_type} detected at {event.location}")
    
    def get_threat_map_data(self) -> pd.DataFrame:
        """Generate threat mapping data"""
        if not self.events:
            return pd.DataFrame()
        
        data = []
        for event in self.events:
            data.append({
                'timestamp': event.timestamp,
                'lat': event.location[0],
                'lon': event.location[1],
                'event_type': event.event_type,
                'confidence': event.confidence,
                'anomaly_prob': event.anomaly_probability,
                'alert_triggered': event.alert_triggered
            })
        return pd.DataFrame(data)

# -----------------------------
# Real-time Audio Processor
# -----------------------------
class RealTimeProcessor:
    def __init__(self, model, event_logger: EventLogger):
        self.model = model
        self.event_logger = event_logger
        self.audio_buffer = np.zeros(int(config.SR * config.DURATION))
        self.processing_queue = queue.Queue(maxsize=100)
        self.current_location = (config.DEFAULT_LAT, config.DEFAULT_LON)
        self.is_running = False
        self.processing_thread = None
    
    def start_processing(self):
        """Start real-time processing"""
        self.is_running = True
        self.processing_thread = threading.Thread(target=self._processing_loop)
        self.processing_thread.start()
    
    def stop_processing(self):
        """Stop processing"""
        self.is_running = False
        if self.processing_thread:
            self.processing_thread.join()
    
    def add_audio_chunk(self, audio_chunk: np.ndarray):
        """Add audio chunk to buffer"""
        if len(audio_chunk) > 0:
            shift_size = len(audio_chunk)
            self.audio_buffer[:-shift_size] = self.audio_buffer[shift_size:]
            self.audio_buffer[-shift_size:] = audio_chunk
            
            if not self.processing_queue.full():
                self.processing_queue.put(self.audio_buffer.copy())
    
    def _processing_loop(self):
        """Main real-time processing loop"""
        while self.is_running:
            try:
                if not self.processing_queue.empty():
                    audio_data = self.processing_queue.get(timeout=1.0)
                    event = self._process_audio_buffer(audio_data)
                    if event:
                        self.event_logger.log_event(event)
                time.sleep(0.1)
            except queue.Empty:
                continue
            except Exception as e:
                logging.error(f"Processing error: {e}")
    
    def _process_audio_buffer(self, audio_data: np.ndarray) -> Optional[AcousticEvent]:
        """Process audio and detect anomalies"""
        try:
            # Convert to mel spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio_data, sr=config.SR, n_mels=config.N_MELS
            )
            mel_db = librosa.power_to_db(mel_spec, ref=np.max)
            mel_input = mel_db[np.newaxis, ..., np.newaxis]
            
            # Model prediction
            prediction = self.model.predict(mel_input, verbose=0)[0]
            
            # Binary classification
            if len(prediction) == 2:
                anomaly_prob = prediction[1]
                event_type = "anomaly" if anomaly_prob > 0.5 else "normal"
                confidence = max(prediction)
            else:
                # Multi-class fallback
                predicted_idx = np.argmax(prediction)
                confidence = prediction[predicted_idx]
                event_type = f"class_{predicted_idx}"
                anomaly_prob = 1.0 - prediction[0] if predicted_idx > 0 else 0.0
            
            return AcousticEvent(
                timestamp=datetime.now(),
                event_type=event_type,
                confidence=float(confidence),
                anomaly_probability=float(anomaly_prob),
                location=self.current_location
            )
            
        except Exception as e:
            logging.error(f"Audio processing error: {e}")
            return None

# -----------------------------
# Performance Benchmarking
# -----------------------------
class PerformanceBenchmark:
    def __init__(self, model):
        self.model = model
    
    def run_snr_benchmark(self, test_samples=30) -> Dict:
        """Benchmark performance across SNR levels"""
        print("🔬 Running SNR robustness benchmark...")
        snr_results = {}
        
        sound_types = ["ambient_noise", "drone"]  # Simplified test
        
        for snr in config.SNR_LEVELS:
            correct = 0
            total = 0
            
            for sound_type in sound_types:
                for _ in range(test_samples // len(sound_types)):
                    # Generate noisy audio
                    audio = generate_robust_audio(sound_type, snr_db=snr)
                    
                    # Process
                    mel_spec = librosa.feature.melspectrogram(
                        y=audio, sr=config.SR, n_mels=config.N_MELS
                    )
                    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
                    mel_input = mel_db[np.newaxis, ..., np.newaxis]
                    
                    prediction = self.model.predict(mel_input, verbose=0)[0]
                    
                    # Check accuracy (simplified)
                    true_is_anomaly = sound_type == "drone"
                    if len(prediction) == 2:
                        pred_is_anomaly = prediction[1] > 0.5
                    else:
                        pred_is_anomaly = np.argmax(prediction) > 0
                    
                    if true_is_anomaly == pred_is_anomaly:
                        correct += 1
                    total += 1
            
            snr_results[snr] = correct / total if total > 0 else 0
        
        return snr_results
    
    def benchmark_inference_speed(self, n_iterations=100) -> Dict:
        """Benchmark inference speed for real-time capability"""
        print("⚡ Benchmarking inference speed...")
        
        # Generate test input
        audio = generate_robust_audio("ambient_noise")
        mel_spec = librosa.feature.melspectrogram(y=audio, sr=config.SR, n_mels=config.N_MELS)
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        mel_input = mel_db[np.newaxis, ..., np.newaxis]
        
        # Warm up
        for _ in range(10):
            _ = self.model.predict(mel_input, verbose=0)
        
        # Benchmark
        start_time = time.time()
        for _ in range(n_iterations):
            _ = self.model.predict(mel_input, verbose=0)
        end_time = time.time()
        
        avg_time = (end_time - start_time) / n_iterations
        
        return {
            "avg_inference_time_ms": avg_time * 1000,
            "fps": 1 / avg_time,
            "real_time_capable": avg_time < (config.DURATION / 4)
        }

# -----------------------------
# Edge Deployment
# -----------------------------
class EdgeDeployment:
    def __init__(self, model):
        self.model = model
    
    def convert_to_tflite(self, quantized=True) -> Optional[bytes]:
        """Convert to TensorFlow Lite for edge deployment"""
        print("📱 Converting to TensorFlow Lite...")
        
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
            
            if quantized:
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
            
            tflite_model = converter.convert()
            
            # Save model
            with open('checkpoints/acoustic_edge.tflite', 'wb') as f:
                f.write(tflite_model)
            
            print(f"✅ TFLite model: {len(tflite_model) / 1024:.1f} KB")
            return tflite_model
            
        except Exception as e:
            print(f"❌ TFLite conversion failed: {e}")
            return None

# -----------------------------
# Streamlit Dashboard
# -----------------------------
def create_dashboard(system_components):
    """Create real-time monitoring dashboard"""
    st.set_page_config(
        page_title="🌊 Underwater Domain Awareness",
        page_icon="🌊",
        layout="wide"
    )
    
    st.title("🌊 Enhanced Underwater Domain Awareness System")
    st.markdown("Real-time Maritime Security Monitoring with AI")
    
    # Sidebar controls
    st.sidebar.header("🎛️ System Controls")
    
    # Real-time processing toggle
    if 'processor_running' not in st.session_state:
        st.session_state.processor_running = False
    
    if st.sidebar.button("🚀 Start Real-time Processing"):
        if not st.session_state.processor_running:
            system_components["processor"].start_processing()
            st.session_state.processor_running = True
            st.sidebar.success("Processing started!")
    
    if st.sidebar.button("⏹️ Stop Processing"):
        if st.session_state.processor_running:
            system_components["processor"].stop_processing()
            st.session_state.processor_running = False
            st.sidebar.info("Processing stopped!")
    
    # Main dashboard tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Live Monitoring", "🔬 Performance", "📱 Edge Deploy", "🗺️ Threat Map"])
    
    with tab1:
        st.header("📊 Live Acoustic Monitoring")
        
        # Status indicators
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            status = "🟢 ACTIVE" if st.session_state.processor_running else "🔴 INACTIVE"
            st.metric("System Status", status)
        
        with col2:
            events = system_components["event_logger"].events
            recent_events = len([e for e in events if e.timestamp > datetime.now() - timedelta(minutes=10)])
            st.metric("Events (10 min)", recent_events)
        
        with col3:
            alerts = len([e for e in events if e.alert_triggered and e.timestamp > datetime.now() - timedelta(hours=1)])
            st.metric("Alerts (1 hour)", alerts)
        
        with col4:
            anomalies = len([e for e in events if e.anomaly_probability > config.ANOMALY_THRESHOLD])
            st.metric("Total Anomalies", anomalies)
        
        # Simulate real-time data for demo
        if st.button("🎲 Simulate Detection Event"):
            # Generate test event
            import random
            sound_type = random.choice(["normal", "drone", "explosion"])
            audio = generate_robust_audio(sound_type)
            
            # Add some noise for realism
            audio = add_ocean_noise(audio, snr_db=15)
            
            # Add to processor
            system_components["processor"].add_audio_chunk(audio[:1024])
            st.success(f"Simulated {sound_type} detection!")
        
        # Recent events table
        if events:
            st.subheader("🕐 Recent Events")
            df = system_components["event_logger"].get_threat_map_data()
            if not df.empty:
                recent_df = df.tail(10).sort_values('timestamp', ascending=False)
                st.dataframe(recent_df, use_container_width=True)
    
    with tab2:
        st.header("🔬 Performance Benchmarking")
        
        if st.button("🧪 Run SNR Robustness Test"):
            with st.spinner("Testing model robustness across noise levels..."):
                snr_results = system_components["benchmark"].run_snr_benchmark(test_samples=20)
                
                # Plot results
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=list(snr_results.keys()),
                    y=list(snr_results.values()),
                    mode='lines+markers',
                    name='Accuracy vs SNR',
                    line=dict(color='blue', width=3)
                ))
                fig.update_layout(
                    title="Model Performance vs Signal-to-Noise Ratio",
                    xaxis_title="SNR (dB)",
                    yaxis_title="Accuracy",
                    yaxis=dict(range=[0, 1])
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Results summary
                best_snr = max(snr_results.items(), key=lambda x: x[1])
                worst_snr = min(snr_results.items(), key=lambda x: x[1])
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Best Performance", f"{best_snr[1]:.3f} @ {best_snr[0]} dB")
                with col2:
                    st.metric("Worst Performance", f"{worst_snr[1]:.3f} @ {worst_snr[0]} dB")
        
        if st.button("⚡ Benchmark Inference Speed"):
            with st.spinner("Measuring inference performance..."):
                speed_results = system_components["benchmark"].benchmark_inference_speed()
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Avg Inference Time", f"{speed_results['avg_inference_time_ms']:.1f} ms")
                with col2:
                    st.metric("Throughput", f"{speed_results['fps']:.1f} FPS")
                with col3:
                    realtime_status = "✅ YES" if speed_results['real_time_capable'] else "❌ NO"
                    st.metric("Real-time Capable", realtime_status)
    
    with tab3:
        st.header("📱 Edge Deployment Optimization")
        
        if st.button("🔄 Convert to TensorFlow Lite"):
            with st.spinner("Converting model for edge deployment..."):
                tflite_model = system_components["edge_deployment"].convert_to_tflite()
                
                if tflite_model:
                    st.success("✅ TensorFlow Lite conversion successful!")
                    
                    # Model size comparison
                    original_size = system_components["model"].count_params() * 4 / 1024  # Rough estimate in KB
                    tflite_size = len(tflite_model) / 1024
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Original Model", f"{original_size:.1f} KB")
                    with col2:
                        st.metric("TFLite Model", f"{tflite_size:.1f} KB")
                    
                    compression_ratio = original_size / tflite_size
                    st.metric("Compression Ratio", f"{compression_ratio:.1f}x smaller")
                    
                    # Download link
                    st.download_button(
                        label="📥 Download TFLite Model",
                        data=tflite_model,
                        file_name="acoustic_classifier_edge.tflite",
                        mime="application/octet-stream"
                    )
                else:
                    st.error("❌ TensorFlow Lite conversion failed!")
    
    with tab4:
        st.header("🗺️ Maritime Threat Mapping")
        
        # Get threat map data
        df = system_components["event_logger"].get_threat_map_data()
        
        if not df.empty:
            # Filter for anomalies
            anomaly_df = df[df['anomaly_prob'] > config.ANOMALY_THRESHOLD]
            
            if not anomaly_df.empty:
                # Create map
                fig = px.scatter_mapbox(
                    anomaly_df,
                    lat="lat",
                    lon="lon",
                    color="anomaly_prob",
                    size="confidence",
                    hover_data=["event_type", "timestamp"],
                    color_continuous_scale="Reds",
                    title="Underwater Threat Detection Map",
                    zoom=10
                )
                
                fig.update_layout(
                    mapbox_style="open-street-map",
                    mapbox=dict(center=dict(lat=config.DEFAULT_LAT, lon=config.DEFAULT_LON)),
                    height=600
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Threat summary
                total_threats = len(anomaly_df)
                high_confidence = len(anomaly_df[anomaly_df['confidence'] > 0.8])
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Total Threats Detected", total_threats)
                with col2:
                    st.metric("High Confidence Threats", high_confidence)
            else:
                st.info("No anomalies detected yet. Simulate some events to see threat mapping.")
        else:
            st.info("No events logged yet. Start real-time processing or simulate events.")

# -----------------------------
# Main Application
# -----------------------------
def main():
    """Main application entry point"""
    # Initialize system
    try:
        model = tf.keras.models.load_model('checkpoints/tensorflow_acoustic_classifier.h5')
        print("✅ Model loaded successfully")
    except:
        st.error("❌ No trained model found. Please train the model first using tensorflow_acoustic_classifier.py")
        return
    
    # Initialize components
    system_components = {
        "model": model,
        "event_logger": EventLogger(),
        "processor": RealTimeProcessor(model, EventLogger()),
        "benchmark": PerformanceBenchmark(model),
        "edge_deployment": EdgeDeployment(model)
    }
    
    # Create dashboard
    create_dashboard(system_components)

if __name__ == "__main__":
    main()