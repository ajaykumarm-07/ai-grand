# Enhanced Maritime Security Dashboard with Live Alerts
# Command-line interface for dashboard with advanced monitoring
# Usage: streamlit run dashboard_app.py

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import threading
import queue
import json
from pathlib import Path
import logging

# Import from enhanced maritime security system
try:
    from src.enhanced_maritime_security import (
        SystemConfig, EventLogger, RealTimeProcessor, 
        PerformanceBenchmark, EdgeDeployment, AcousticEvent
    )
    ENHANCED_SYSTEM_AVAILABLE = True
except ImportError:
    ENHANCED_SYSTEM_AVAILABLE = False
    st.error("❌ Enhanced maritime security system not available. Please ensure all dependencies are installed.")

# Import TensorFlow for model loading
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    st.error("❌ TensorFlow not available. Please install TensorFlow.")

# Configure page
st.set_page_config(
    page_title="🌊 Maritime Security Command Center",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f4e79;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .alert-box {
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    .alert-critical {
        background-color: #ff4444;
        color: white;
    }
    .alert-warning {
        background-color: #ffaa00;
        color: white;
    }
    .alert-info {
        background-color: #4CAF50;
        color: white;
    }
    .status-active {
        color: #4CAF50;
        font-weight: bold;
    }
    .status-inactive {
        color: #ff4444;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

class DashboardState:
    """Manage dashboard state and real-time data"""
    
    def __init__(self):
        self.system_components = None
        self.is_initialized = False
        self.real_time_data = queue.Queue(maxsize=1000)
        self.alert_queue = queue.Queue(maxsize=100)
        
    def initialize_system(self):
        """Initialize the maritime security system"""
        if not ENHANCED_SYSTEM_AVAILABLE or not TF_AVAILABLE:
            return False
            
        try:
            # Load trained model
            model_path = 'checkpoints/tensorflow_acoustic_classifier.h5'
            if not Path(model_path).exists():
                st.error(f"❌ Model not found: {model_path}")
                return False
                
            model = tf.keras.models.load_model(model_path)
            
            # Initialize system components
            event_logger = EventLogger()
            processor = RealTimeProcessor(model, event_logger)
            benchmark = PerformanceBenchmark(model)
            edge_deployment = EdgeDeployment(model)
            
            self.system_components = {
                "model": model,
                "event_logger": event_logger,
                "processor": processor,
                "benchmark": benchmark,
                "edge_deployment": edge_deployment
            }
            
            self.is_initialized = True
            return True
            
        except Exception as e:
            st.error(f"❌ System initialization failed: {e}")
            return False

# Initialize dashboard state
if 'dashboard_state' not in st.session_state:
    st.session_state.dashboard_state = DashboardState()

def create_main_header():
    """Create main dashboard header"""
    st.markdown("""
        <div class="main-header">
            🌊 Maritime Security Command Center
        </div>
        <p style="text-align: center; color: #666; font-size: 1.1rem;">
            Real-time Underwater Domain Awareness & Threat Detection
        </p>
    """, unsafe_allow_html=True)

def create_system_status():
    """Create system status section"""
    st.header("🎛️ System Status & Controls")
    
    # Initialize system if not done
    if not st.session_state.dashboard_state.is_initialized:
        if st.button("🚀 Initialize Maritime Security System", key="init_system"):
            with st.spinner("Initializing system..."):
                success = st.session_state.dashboard_state.initialize_system()
                if success:
                    st.success("✅ System initialized successfully!")
                    st.rerun()
                else:
                    st.error("❌ System initialization failed!")
        return False
    
    # System controls
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if 'processing_active' not in st.session_state:
            st.session_state.processing_active = False
            
        if st.button("🚀 Start Monitoring" if not st.session_state.processing_active else "⏹️ Stop Monitoring"):
            if not st.session_state.processing_active:
                st.session_state.dashboard_state.system_components["processor"].start_processing()
                st.session_state.processing_active = True
                st.success("Monitoring started!")
            else:
                st.session_state.dashboard_state.system_components["processor"].stop_processing()
                st.session_state.processing_active = False
                st.info("Monitoring stopped!")
            st.rerun()
    
    with col2:
        if st.button("🎲 Simulate Event"):
            simulate_detection_event()
            st.success("Event simulated!")
    
    with col3:
        if st.button("📊 Performance Test"):
            run_performance_test()
    
    with col4:
        if st.button("🚨 Test Alert System"):
            test_alert_system()
    
    return True

def simulate_detection_event():
    """Simulate a detection event for testing"""
    if not st.session_state.dashboard_state.is_initialized:
        return
        
    import random
    
    # Create simulated event
    event_types = ["normal", "drone", "underwater_explosion", "sonar_ping"]
    selected_type = random.choice(event_types)
    
    # Generate random coordinates near default location
    base_lat, base_lon = 40.7128, -74.0060
    lat_offset = random.uniform(-0.01, 0.01)
    lon_offset = random.uniform(-0.01, 0.01)
    
    anomaly_prob = random.uniform(0.8, 0.95) if selected_type != "normal" else random.uniform(0.1, 0.3)
    
    event = AcousticEvent(
        timestamp=datetime.now(),
        event_type=selected_type,
        confidence=random.uniform(0.7, 0.95),
        anomaly_probability=anomaly_prob,
        location=(base_lat + lat_offset, base_lon + lon_offset),
        alert_triggered=anomaly_prob > 0.7
    )
    
    # Log event
    st.session_state.dashboard_state.system_components["event_logger"].log_event(event)

def run_performance_test():
    """Run performance benchmark"""
    if not st.session_state.dashboard_state.is_initialized:
        return
        
    with st.spinner("Running performance benchmark..."):
        benchmark = st.session_state.dashboard_state.system_components["benchmark"]
        
        # Run speed test
        speed_results = benchmark.benchmark_inference_speed(n_iterations=50)
        
        st.success("Performance test completed!")
        st.json(speed_results)

def test_alert_system():
    """Test the alert system"""
    # Create high-priority test event
    test_event = AcousticEvent(
        timestamp=datetime.now(),
        event_type="TEST_ALERT",
        confidence=0.95,
        anomaly_probability=0.98,
        location=(40.7128, -74.0060),
        alert_triggered=True
    )
    
    if st.session_state.dashboard_state.is_initialized:
        st.session_state.dashboard_state.system_components["event_logger"].log_event(test_event)
    
    st.warning("🚨 TEST ALERT: High-confidence anomaly detected!")

def create_live_metrics():
    """Create live metrics dashboard"""
    st.header("📊 Live System Metrics")
    
    if not st.session_state.dashboard_state.is_initialized:
        st.info("Initialize system to view live metrics")
        return
    
    # Get current events
    events = st.session_state.dashboard_state.system_components["event_logger"].events
    
    # Calculate metrics
    total_events = len(events)
    recent_events = len([e for e in events if e.timestamp > datetime.now() - timedelta(minutes=10)])
    anomalies_today = len([e for e in events if e.anomaly_probability > 0.7 and 
                          e.timestamp > datetime.now() - timedelta(days=1)])
    alerts_last_hour = len([e for e in events if e.alert_triggered and 
                           e.timestamp > datetime.now() - timedelta(hours=1)])
    
    # Display metrics in columns
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        status = "🟢 ACTIVE" if st.session_state.get('processing_active', False) else "🔴 INACTIVE"
        st.metric("System Status", status)
    
    with col2:
        st.metric("Total Events", total_events)
    
    with col3:
        st.metric("Recent (10m)", recent_events, delta=recent_events-5 if recent_events > 5 else None)
    
    with col4:
        st.metric("Anomalies Today", anomalies_today, delta="⚠️" if anomalies_today > 10 else None)
    
    with col5:
        st.metric("Alerts (1h)", alerts_last_hour, delta="🚨" if alerts_last_hour > 5 else None)

def create_real_time_charts():
    """Create real-time monitoring charts"""
    st.header("📈 Real-time Monitoring")
    
    if not st.session_state.dashboard_state.is_initialized:
        st.info("Initialize system to view real-time charts")
        return
    
    events = st.session_state.dashboard_state.system_components["event_logger"].events
    
    if not events:
        st.info("No events detected yet. Simulate some events to see charts.")
        return
    
    # Create DataFrame from events
    df = pd.DataFrame([
        {
            'timestamp': e.timestamp,
            'event_type': e.event_type,
            'confidence': e.confidence,
            'anomaly_prob': e.anomaly_probability,
            'alert': e.alert_triggered
        }
        for e in events[-100:]  # Last 100 events
    ])
    
    # Create subplots
    col1, col2 = st.columns(2)
    
    with col1:
        # Time series of anomaly probability
        fig_timeseries = go.Figure()
        
        fig_timeseries.add_trace(go.Scatter(
            x=df['timestamp'],
            y=df['anomaly_prob'],
            mode='lines+markers',
            name='Anomaly Probability',
            line=dict(color='red', width=2),
            marker=dict(size=4)
        ))
        
        # Add threshold line
        fig_timeseries.add_hline(y=0.7, line_dash="dash", line_color="orange", 
                               annotation_text="Alert Threshold")
        
        fig_timeseries.update_layout(
            title="Anomaly Detection Timeline",
            xaxis_title="Time",
            yaxis_title="Anomaly Probability",
            height=400
        )
        
        st.plotly_chart(fig_timeseries, use_container_width=True)
    
    with col2:
        # Event type distribution
        event_counts = df['event_type'].value_counts()
        
        fig_pie = go.Figure(data=[go.Pie(
            labels=event_counts.index,
            values=event_counts.values,
            hole=0.3
        )])
        
        fig_pie.update_layout(
            title="Event Type Distribution",
            height=400
        )
        
        st.plotly_chart(fig_pie, use_container_width=True)

def create_threat_map():
    """Create threat mapping visualization"""
    st.header("🗺️ Maritime Threat Map")
    
    if not st.session_state.dashboard_state.is_initialized:
        st.info("Initialize system to view threat map")
        return
    
    # Get threat map data
    df = st.session_state.dashboard_state.system_components["event_logger"].get_threat_map_data()
    
    if df.empty:
        st.info("No events to display. Simulate some events to see the threat map.")
        return
    
    # Filter for significant events
    significant_events = df[df['anomaly_prob'] > 0.5]
    
    if significant_events.empty:
        st.info("No significant threats detected.")
        return
    
    # Create map
    fig = px.scatter_mapbox(
        significant_events,
        lat="lat",
        lon="lon",
        color="anomaly_prob",
        size="confidence",
        hover_data=["event_type", "timestamp"],
        color_continuous_scale="Reds",
        title="Real-time Threat Detection Map",
        zoom=10,
        height=600
    )
    
    fig.update_layout(
        mapbox_style="open-street-map",
        mapbox=dict(
            center=dict(lat=40.7128, lon=-74.0060)
        )
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Threat summary
    col1, col2, col3 = st.columns(3)
    
    with col1:
        high_threats = len(significant_events[significant_events['anomaly_prob'] > 0.8])
        st.metric("High Threat Events", high_threats)
    
    with col2:
        alerts_triggered = len(significant_events[significant_events['alert_triggered'] == True])
        st.metric("Alerts Triggered", alerts_triggered)
    
    with col3:
        latest_event = significant_events.iloc[-1] if not significant_events.empty else None
        if latest_event is not None:
            time_since = (datetime.now() - pd.to_datetime(latest_event['timestamp'])).total_seconds()
            st.metric("Last Event", f"{time_since:.0f}s ago")

def create_alert_center():
    """Create alert management center"""
    st.header("🚨 Alert Management Center")
    
    if not st.session_state.dashboard_state.is_initialized:
        st.info("Initialize system to view alerts")
        return
    
    events = st.session_state.dashboard_state.system_components["event_logger"].events
    alerts = [e for e in events if e.alert_triggered]
    
    if not alerts:
        st.success("✅ No active alerts")
        return
    
    # Recent alerts
    recent_alerts = [a for a in alerts if a.timestamp > datetime.now() - timedelta(hours=24)]
    
    st.subheader(f"🔔 Recent Alerts ({len(recent_alerts)} in last 24h)")
    
    for alert in recent_alerts[-10:]:  # Show last 10 alerts
        time_ago = (datetime.now() - alert.timestamp).total_seconds()
        
        if time_ago < 3600:  # Less than 1 hour
            time_str = f"{time_ago/60:.0f}m ago"
            alert_class = "alert-critical"
        elif time_ago < 86400:  # Less than 24 hours
            time_str = f"{time_ago/3600:.0f}h ago"
            alert_class = "alert-warning"
        else:
            time_str = f"{time_ago/86400:.0f}d ago"
            alert_class = "alert-info"
        
        st.markdown(f"""
        <div class="alert-box {alert_class}">
            <strong>🚨 {alert.event_type.upper()}</strong> | 
            Confidence: {alert.confidence:.3f} | 
            Location: {alert.location[0]:.4f}, {alert.location[1]:.4f} | 
            {time_str}
        </div>
        """, unsafe_allow_html=True)

def create_performance_tab():
    """Create performance monitoring tab"""
    st.header("⚡ Performance & System Health")
    
    if not st.session_state.dashboard_state.is_initialized:
        st.info("Initialize system to view performance metrics")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔬 Model Performance")
        
        if st.button("Run SNR Robustness Test"):
            with st.spinner("Testing model robustness..."):
                benchmark = st.session_state.dashboard_state.system_components["benchmark"]
                snr_results = benchmark.run_snr_benchmark(test_samples=20)
                
                # Plot results
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=list(snr_results.keys()),
                    y=list(snr_results.values()),
                    mode='lines+markers',
                    name='Accuracy vs SNR'
                ))
                fig.update_layout(
                    title="Model Robustness vs Signal-to-Noise Ratio",
                    xaxis_title="SNR (dB)",
                    yaxis_title="Accuracy"
                )
                st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📱 Edge Deployment")
        
        if st.button("Convert to TensorFlow Lite"):
            with st.spinner("Converting model for edge deployment..."):
                edge = st.session_state.dashboard_state.system_components["edge_deployment"]
                tflite_model = edge.convert_to_tflite()
                
                if tflite_model:
                    st.success("✅ TensorFlow Lite conversion successful!")
                    st.download_button(
                        label="📥 Download TFLite Model",
                        data=tflite_model,
                        file_name="maritime_security_edge.tflite",
                        mime="application/octet-stream"
                    )

def main():
    """Main dashboard application"""
    # Create header
    create_main_header()
    
    # Sidebar navigation
    st.sidebar.title("🎛️ Navigation")
    
    # System initialization and status
    system_ready = create_system_status()
    
    if not system_ready:
        st.info("Please initialize the system to access all features.")
        return
    
    # Main dashboard tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Live Dashboard", 
        "🗺️ Threat Map", 
        "🚨 Alerts", 
        "⚡ Performance",
        "📋 Event Log"
    ])
    
    with tab1:
        create_live_metrics()
        create_real_time_charts()
    
    with tab2:
        create_threat_map()
    
    with tab3:
        create_alert_center()
    
    with tab4:
        create_performance_tab()
    
    with tab5:
        st.header("📋 Event Log")
        if st.session_state.dashboard_state.is_initialized:
            df = st.session_state.dashboard_state.system_components["event_logger"].get_threat_map_data()
            if not df.empty:
                st.dataframe(df.sort_values('timestamp', ascending=False), use_container_width=True)
            else:
                st.info("No events logged yet.")
    
    # Auto-refresh option
    if st.sidebar.checkbox("🔄 Auto-refresh (10s)", value=False):
        time.sleep(10)
        st.rerun()

if __name__ == "__main__":
    main()