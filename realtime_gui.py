# Real-time Streamlit GUI for Underwater Acoustic Anomaly Detection
# Interactive demonstration with live audio classification and spectrogram visualization
# Usage: streamlit run src/realtime_gui.py

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
import time
from datetime import datetime, timedelta
import threading
import queue
from pathlib import Path
import logging
from typing import List, Dict, Optional

# Import from real-time system
try:
    from realtime_acoustic_system import (
        RealTimeSystemFactory, RealTimeAcousticEngine, 
        DetectionResult, performance_monitor, config
    )
    REALTIME_SYSTEM_AVAILABLE = True
except ImportError:
    REALTIME_SYSTEM_AVAILABLE = False
    st.error("❌ Real-time system not available. Please ensure realtime_acoustic_system.py is in the same directory.")

# Configure Streamlit page
st.set_page_config(
    page_title="🌊 Real-time Underwater Acoustic Detection",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for real-time dashboard
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1e3a8a;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #3b82f6 0%, #1e40af 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .status-active {
        color: #10b981;
        font-weight: bold;
    }
    .status-inactive {
        color: #ef4444;
        font-weight: bold;
    }
    .anomaly-alert {
        background-color: #fef2f2;
        border: 2px solid #ef4444;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .normal-status {
        background-color: #f0fdf4;
        border: 2px solid #10b981;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .latency-good {
        color: #10b981;
        font-weight: bold;
    }
    .latency-warning {
        color: #f59e0b;
        font-weight: bold;
    }
    .latency-critical {
        color: #ef4444;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'realtime_engine' not in st.session_state:
    st.session_state.realtime_engine = None
if 'is_processing' not in st.session_state:
    st.session_state.is_processing = False
if 'detection_history' not in st.session_state:
    st.session_state.detection_history = []
if 'spectrogram_history' not in st.session_state:
    st.session_state.spectrogram_history = []
if 'performance_history' not in st.session_state:
    st.session_state.performance_history = []

class GUIManager:
    """Manages the Streamlit GUI for real-time acoustic detection"""
    
    def __init__(self):
        self.logger = logging.getLogger("GUIManager")
        self.max_history = 100
        
    def create_main_header(self):
        """Create main dashboard header"""
        st.markdown("""
            <div class="main-header">
                🌊 Real-time Underwater Acoustic Anomaly Detection
            </div>
            <p style="text-align: center; color: #64748b; font-size: 1.1rem;">
                Sub-100ms Latency • Live Classification • Spectrogram Visualization
            </p>
        """, unsafe_allow_html=True)
    
    def create_system_controls(self):
        """Create system control panel"""
        st.header("🎛️ System Controls")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if st.button("🚀 Initialize System", disabled=st.session_state.realtime_engine is not None):
                self._initialize_system()
        
        with col2:
            if st.session_state.realtime_engine is not None:
                if st.button("▶️ Start" if not st.session_state.is_processing else "⏹️ Stop"):
                    self._toggle_processing()
        
        with col3:
            if st.button("🔄 Reset History"):
                self._reset_history()
        
        with col4:
            auto_refresh = st.checkbox("🔄 Auto-refresh", value=True)
            if auto_refresh:
                time.sleep(0.1)
                st.rerun()
        
        return auto_refresh
    
    def create_system_status(self):
        """Create system status display"""
        if st.session_state.realtime_engine is None:
            st.warning("⚠️ System not initialized. Click 'Initialize System' to begin.")
            return
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        # System status
        with col1:
            status = "🟢 ACTIVE" if st.session_state.is_processing else "🔴 INACTIVE"
            st.metric("System Status", status)
        
        # Get latest performance stats
        stats = performance_monitor.get_current_stats()
        
        with col2:
            if 'avg_total_latency_ms' in stats:
                latency = stats['avg_total_latency_ms']
                latency_class = self._get_latency_class(latency)
                st.metric("Avg Latency", f"{latency:.1f}ms", delta=f"Target: <{config.max_latency_ms}ms")
            else:
                st.metric("Avg Latency", "N/A")
        
        with col3:
            if 'throughput_hz' in stats:
                throughput = stats['throughput_hz']
                st.metric("Throughput", f"{throughput:.1f} Hz")
            else:
                st.metric("Throughput", "N/A")
        
        with col4:
            if 'latency_compliance' in stats:
                compliance = stats['latency_compliance']
                st.metric("Latency Compliance", f"{compliance:.1f}%")
            else:
                st.metric("Latency Compliance", "N/A")
        
        with col5:
            detections = len(st.session_state.detection_history)
            anomalies = sum(1 for d in st.session_state.detection_history if d.is_anomaly)
            st.metric("Total Detections", detections, delta=f"{anomalies} anomalies")
    
    def create_live_classification(self):
        """Create live classification display"""
        st.header("🔍 Live Classification")
        
        if not st.session_state.detection_history:
            st.info("No detections yet. Start the system to see live classifications.")
            return
        
        # Get latest detection
        latest_detection = st.session_state.detection_history[-1]
        
        # Create detection status display
        if latest_detection.is_anomaly:
            st.markdown(f"""
            <div class="anomaly-alert">
                <h3>🚨 ANOMALY DETECTED</h3>
                <p><strong>Type:</strong> {latest_detection.event_type}</p>
                <p><strong>Confidence:</strong> {latest_detection.confidence:.3f}</p>
                <p><strong>Anomaly Probability:</strong> {latest_detection.anomaly_probability:.3f}</p>
                <p><strong>Timestamp:</strong> {latest_detection.timestamp}</p>
                <p><strong>Latency:</strong> {latest_detection.total_latency_ms:.1f}ms</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="normal-status">
                <h3>✅ NORMAL OPERATION</h3>
                <p><strong>Type:</strong> {latest_detection.event_type}</p>
                <p><strong>Confidence:</strong> {latest_detection.confidence:.3f}</p>
                <p><strong>Anomaly Probability:</strong> {latest_detection.anomaly_probability:.3f}</p>
                <p><strong>Timestamp:</strong> {latest_detection.timestamp}</p>
                <p><strong>Latency:</strong> {latest_detection.total_latency_ms:.1f}ms</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Classification timeline
        if len(st.session_state.detection_history) >= 2:
            self._create_classification_timeline()
    
    def create_spectrogram_visualization(self):
        """Create real-time spectrogram visualization"""
        st.header("📊 Live Spectrogram")
        
        if not st.session_state.spectrogram_history:
            st.info("No spectrograms available. Start the system to see live visualizations.")
            return
        
        # Get latest spectrogram
        timestamp, spectrogram = st.session_state.spectrogram_history[-1]
        
        # Create spectrogram plot
        fig = go.Figure(data=go.Heatmap(
            z=spectrogram,
            colorscale='Viridis',
            hovertemplate='Mel Bin: %{y}<br>Time: %{x}<br>Power: %{z:.2f}<extra></extra>'
        ))
        
        fig.update_layout(
            title=f"Live Mel Spectrogram - {datetime.fromtimestamp(timestamp).strftime('%H:%M:%S')}",
            xaxis_title="Time Frames",
            yaxis_title="Mel Frequency Bins",
            height=400,
            width=800
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Spectrogram waterfall (multiple recent spectrograms)
        if len(st.session_state.spectrogram_history) > 1:
            self._create_spectrogram_waterfall()
    
    def create_performance_dashboard(self):
        """Create performance monitoring dashboard"""
        st.header("⚡ Performance Dashboard")
        
        if not st.session_state.performance_history:
            st.info("No performance data available. Start the system to see performance metrics.")
            return
        
        # Create performance plots
        df = pd.DataFrame(st.session_state.performance_history)
        
        # Latency over time
        fig_latency = go.Figure()
        
        fig_latency.add_trace(go.Scatter(
            x=df.index,
            y=df['total_latency_ms'],
            mode='lines+markers',
            name='Total Latency',
            line=dict(color='#3b82f6', width=2)
        ))
        
        fig_latency.add_trace(go.Scatter(
            x=df.index,
            y=df['inference_time_ms'],
            mode='lines',
            name='Inference Time',
            line=dict(color='#10b981', width=1)
        ))
        
        fig_latency.add_trace(go.Scatter(
            x=df.index,
            y=df['preprocessing_time_ms'],
            mode='lines',
            name='Preprocessing Time',
            line=dict(color='#f59e0b', width=1)
        ))
        
        # Add latency threshold line
        fig_latency.add_hline(
            y=config.max_latency_ms,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Target: {config.max_latency_ms}ms"
        )
        
        fig_latency.update_layout(
            title="Processing Latency Over Time",
            xaxis_title="Detection #",
            yaxis_title="Latency (ms)",
            height=400
        )
        
        st.plotly_chart(fig_latency, use_container_width=True)
        
        # Performance statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📈 Latency Statistics")
            latency_stats = df['total_latency_ms'].describe()
            for stat, value in latency_stats.items():
                st.metric(stat.title(), f"{value:.2f}ms")
        
        with col2:
            st.subheader("🎯 Performance Targets")
            avg_latency = df['total_latency_ms'].mean()
            compliance = (df['total_latency_ms'] <= config.max_latency_ms).mean() * 100
            
            st.metric("Average Latency", f"{avg_latency:.1f}ms")
            st.metric("Target Compliance", f"{compliance:.1f}%")
            st.metric("Real-time Capable", "✅ Yes" if avg_latency < config.max_latency_ms else "❌ No")
    
    def _initialize_system(self):
        """Initialize the real-time system"""
        try:
            with st.spinner("Initializing real-time acoustic system..."):
                # Create system with optimized settings
                st.session_state.realtime_engine = RealTimeSystemFactory.create_default_system(
                    use_tflite=True  # Use TFLite for better performance
                )
                
                # Add callback for real-time updates
                st.session_state.realtime_engine.add_detection_callback(self._detection_callback)
                
            st.success("✅ System initialized successfully!")
            
        except Exception as e:
            st.error(f"❌ Failed to initialize system: {e}")
            st.session_state.realtime_engine = None
    
    def _toggle_processing(self):
        """Toggle real-time processing"""
        if st.session_state.realtime_engine is None:
            return
        
        try:
            if st.session_state.is_processing:
                # Stop processing
                st.session_state.realtime_engine.stop_processing()
                st.session_state.is_processing = False
                st.success("⏹️ Processing stopped")
            else:
                # Start processing
                if st.session_state.realtime_engine.start_processing():
                    st.session_state.is_processing = True
                    st.success("▶️ Processing started")
                    
                    # Start background thread to collect results
                    threading.Thread(target=self._collect_results, daemon=True).start()
                else:
                    st.error("❌ Failed to start processing")
                    
        except Exception as e:
            st.error(f"❌ Error toggling processing: {e}")
    
    def _reset_history(self):
        """Reset all history data"""
        st.session_state.detection_history = []
        st.session_state.spectrogram_history = []
        st.session_state.performance_history = []
        performance_monitor.reset_metrics()
        st.success("🔄 History reset successfully")
    
    def _detection_callback(self, result: DetectionResult):
        """Callback for new detection results"""
        # This runs in the processing thread, so we need to be thread-safe
        pass  # Results are collected in _collect_results method
    
    def _collect_results(self):
        """Background thread to collect results from the engine"""
        while st.session_state.is_processing:
            try:
                # Get latest results
                results = st.session_state.realtime_engine.get_latest_results(max_results=10)
                for result in results:
                    st.session_state.detection_history.append(result)
                    
                    # Add to performance history
                    st.session_state.performance_history.append({
                        'total_latency_ms': result.total_latency_ms,
                        'inference_time_ms': result.inference_time_ms,
                        'preprocessing_time_ms': result.preprocessing_time_ms,
                        'confidence': result.confidence,
                        'anomaly_probability': result.anomaly_probability
                    })
                
                # Get latest spectrograms
                spectrograms = st.session_state.realtime_engine.get_latest_spectrograms(max_spectrograms=5)
                for timestamp, spectrogram in spectrograms:
                    st.session_state.spectrogram_history.append((timestamp, spectrogram))
                
                # Limit history size
                if len(st.session_state.detection_history) > self.max_history:
                    st.session_state.detection_history = st.session_state.detection_history[-self.max_history:]
                
                if len(st.session_state.spectrogram_history) > self.max_history:
                    st.session_state.spectrogram_history = st.session_state.spectrogram_history[-self.max_history:]
                
                if len(st.session_state.performance_history) > self.max_history:
                    st.session_state.performance_history = st.session_state.performance_history[-self.max_history:]
                
                time.sleep(0.1)  # 100ms update interval
                
            except Exception as e:
                logging.error(f"Error collecting results: {e}")
                time.sleep(1.0)
    
    def _get_latency_class(self, latency: float) -> str:
        """Get CSS class based on latency value"""
        if latency <= config.max_latency_ms * 0.7:
            return "latency-good"
        elif latency <= config.max_latency_ms:
            return "latency-warning"
        else:
            return "latency-critical"
    
    def _create_classification_timeline(self):
        """Create classification timeline chart"""
        recent_detections = st.session_state.detection_history[-50:]  # Last 50 detections
        
        times = [d.timestamp for d in recent_detections]
        anomaly_probs = [d.anomaly_probability for d in recent_detections]
        colors = ['red' if d.is_anomaly else 'green' for d in recent_detections]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=list(range(len(times))),
            y=anomaly_probs,
            mode='lines+markers',
            marker=dict(color=colors, size=6),
            line=dict(color='blue', width=1),
            name='Anomaly Probability'
        ))
        
        fig.add_hline(
            y=config.anomaly_threshold,
            line_dash="dash",
            line_color="orange",
            annotation_text=f"Threshold: {config.anomaly_threshold}"
        )
        
        fig.update_layout(
            title="Classification Timeline (Last 50 Detections)",
            xaxis_title="Detection #",
            yaxis_title="Anomaly Probability",
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _create_spectrogram_waterfall(self):
        """Create waterfall display of recent spectrograms"""
        st.subheader("📊 Spectrogram Waterfall")
        
        recent_spectrograms = st.session_state.spectrogram_history[-10:]  # Last 10 spectrograms
        
        if len(recent_spectrograms) < 2:
            return
        
        # Stack spectrograms for waterfall display
        stacked_data = []
        timestamps = []
        
        for i, (timestamp, spectrogram) in enumerate(recent_spectrograms):
            # Take mean across time for each frequency bin
            freq_profile = np.mean(spectrogram, axis=1)
            stacked_data.append(freq_profile)
            timestamps.append(datetime.fromtimestamp(timestamp).strftime('%H:%M:%S'))
        
        stacked_array = np.array(stacked_data).T  # Transpose for proper orientation
        
        fig = go.Figure(data=go.Heatmap(
            z=stacked_array,
            y=list(range(len(stacked_array))),
            x=timestamps,
            colorscale='Viridis',
            hovertemplate='Time: %{x}<br>Freq Bin: %{y}<br>Power: %{z:.2f}<extra></extra>'
        ))
        
        fig.update_layout(
            title="Spectrogram Waterfall (Recent History)",
            xaxis_title="Time",
            yaxis_title="Mel Frequency Bins",
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)

def main():
    """Main application function"""
    # Check if real-time system is available
    if not REALTIME_SYSTEM_AVAILABLE:
        st.error("Real-time system not available. Please check your installation.")
        return
    
    # Create GUI manager
    gui_manager = GUIManager()
    
    # Create main interface
    gui_manager.create_main_header()
    
    # System controls
    auto_refresh = gui_manager.create_system_controls()
    
    # System status
    gui_manager.create_system_status()
    
    # Create tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Live Classification",
        "📊 Spectrograms", 
        "⚡ Performance",
        "📋 Event Log"
    ])
    
    with tab1:
        gui_manager.create_live_classification()
    
    with tab2:
        gui_manager.create_spectrogram_visualization()
    
    with tab3:
        gui_manager.create_performance_dashboard()
    
    with tab4:
        st.header("📋 Detection Event Log")
        if st.session_state.detection_history:
            # Create DataFrame from detection history
            log_data = []
            for i, detection in enumerate(st.session_state.detection_history[-50:]):  # Last 50 events
                log_data.append({
                    'ID': i + 1,
                    'Timestamp': datetime.fromtimestamp(detection.timestamp).strftime('%H:%M:%S.%f')[:-3],
                    'Type': detection.event_type,
                    'Confidence': f"{detection.confidence:.3f}",
                    'Anomaly Prob': f"{detection.anomaly_probability:.3f}",
                    'Is Anomaly': "🚨" if detection.is_anomaly else "✅",
                    'Latency (ms)': f"{detection.total_latency_ms:.1f}"
                })
            
            df = pd.DataFrame(log_data)
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No detection events logged yet.")
    
    # Sidebar with additional controls and information
    with st.sidebar:
        st.header("⚙️ System Configuration")
        
        # Display current configuration
        st.subheader("📋 Current Settings")
        st.write(f"**Sample Rate:** {config.sample_rate} Hz")
        st.write(f"**Audio Duration:** {config.audio_duration} s")
        st.write(f"**Mel Bins:** {config.n_mels}")
        st.write(f"**Max Latency:** {config.max_latency_ms} ms")
        st.write(f"**Anomaly Threshold:** {config.anomaly_threshold}")
        
        # Performance summary
        if st.session_state.performance_history:
            st.subheader("📊 Performance Summary")
            df_perf = pd.DataFrame(st.session_state.performance_history)
            
            avg_latency = df_perf['total_latency_ms'].mean()
            max_latency = df_perf['total_latency_ms'].max()
            compliance = (df_perf['total_latency_ms'] <= config.max_latency_ms).mean() * 100
            
            st.metric("Avg Latency", f"{avg_latency:.1f} ms")
            st.metric("Max Latency", f"{max_latency:.1f} ms")
            st.metric("Compliance", f"{compliance:.1f}%")
        
        # System information
        st.subheader("ℹ️ System Info")
        st.write("**Status:** Real-time Processing Ready")
        st.write("**Architecture:** Modular & Scalable")
        st.write("**Deployment:** Edge Optimized")
        st.write("**Integration:** Hydrophone Ready")

if __name__ == "__main__":
    main()