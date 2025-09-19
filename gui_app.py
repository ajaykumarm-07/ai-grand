"""
Streamlit GUI Application for Real-time Underwater Acoustic Anomaly Detection

This module provides the main GUI interface for monitoring, controlling,
and visualizing the real-time acoustic detection system.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import asyncio
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import logging

# Import our modules
from inference import InferenceController, InferenceResult, create_inference_controller
from model import ModelManager
from monitor import PerformanceTracker


class StreamlitGUI:
    """Main Streamlit GUI application"""
    
    def __init__(self):
        self.controller = None
        self.setup_page_config()
        self.initialize_session_state()
    
    def setup_page_config(self):
        """Setup Streamlit page configuration"""
        st.set_page_config(
            page_title="🌊 Underwater Acoustic Detection",
            page_icon="🌊",
            layout="wide",
            initial_sidebar_state="expanded"
        )
    
    def initialize_session_state(self):
        """Initialize Streamlit session state"""
        if 'system_running' not in st.session_state:
            st.session_state.system_running = False
        
        if 'detection_history' not in st.session_state:
            st.session_state.detection_history = []
        
        if 'performance_history' not in st.session_state:
            st.session_state.performance_history = []
        
        if 'alert_history' not in st.session_state:
            st.session_state.alert_history = []
        
        if 'controller' not in st.session_state:
            st.session_state.controller = None
        
        if 'last_update' not in st.session_state:
            st.session_state.last_update = datetime.now()
    
    def render_header(self):
        """Render application header"""
        st.title("🌊 Real-time Underwater Acoustic Anomaly Detection")
        st.markdown("*Sub-100ms latency acoustic detection with live monitoring*")
        
        # Status indicator
        if st.session_state.system_running:
            st.success("✅ System Running")
        else:
            st.error("❌ System Stopped")
    
    def render_sidebar(self):
        """Render control sidebar"""
        with st.sidebar:
            st.header("🎛️ System Control")
            
            # System control buttons
            if not st.session_state.system_running:
                if st.button("▶️ Start System", type="primary", use_container_width=True):
                    self.start_system()
            else:
                if st.button("🛑 Stop System", type="secondary", use_container_width=True):
                    self.stop_system()
            
            st.divider()
            
            # Configuration section
            st.subheader("⚙️ Configuration")
            
            # Model settings
            framework = st.selectbox(
                "Framework", 
                ["tensorflow", "pytorch"], 
                index=0
            )
            
            model_type = st.selectbox(
                "Model Type", 
                ["cnn", "transformer", "hybrid"], 
                index=0
            )
            
            target_latency = st.slider(
                "Target Latency (ms)", 
                min_value=50, 
                max_value=200, 
                value=100, 
                step=10
            )
            
            confidence_threshold = st.slider(
                "Confidence Threshold", 
                min_value=0.5, 
                max_value=0.95, 
                value=0.7, 
                step=0.05
            )
            
            # Data source settings
            st.subheader("📡 Data Source")
            use_simulation = st.checkbox("Use Simulated Data", value=True)
            
            if not use_simulation:
                sensor_config_file = st.text_input(
                    "Sensor Config File", 
                    value="sensor_config.yaml"
                )
            
            # Alert settings
            st.subheader("🚨 Alert Settings")
            alert_threshold = st.slider(
                "Alert Threshold", 
                min_value=0.6, 
                max_value=0.95, 
                value=0.8, 
                step=0.05
            )
            
            alert_cooldown = st.slider(
                "Alert Cooldown (s)", 
                min_value=1, 
                max_value=30, 
                value=5
            )
            
            # Store configuration in session state
            st.session_state.config = {
                'inference': {
                    'target_latency_ms': target_latency,
                    'confidence_threshold': confidence_threshold,
                    'input_queue_size': 50,
                    'output_queue_size': 100
                },
                'data_pipeline': {
                    'sample_rate': 48000,
                    'n_mels': 128,
                    'chunk_duration': 1.0,
                    'anomaly_probability': 0.2,
                    'use_simulation': use_simulation
                },
                'model': {
                    'framework': framework,
                    'model_type': model_type,
                    'input_shape': (128, 94, 1) if framework == 'tensorflow' else (1, 128, 94)
                },
                'alerts': {
                    'alert_threshold': alert_threshold,
                    'alert_cooldown_seconds': alert_cooldown
                }
            }
            
            st.divider()
            
            # Auto-refresh settings
            st.subheader("🔄 Display Settings")
            auto_refresh = st.checkbox("Auto-refresh", value=True)
            refresh_rate = st.slider("Refresh Rate (s)", 1, 10, 2)
            
            # Auto-refresh logic
            if auto_refresh and st.session_state.system_running:
                time.sleep(refresh_rate)
                st.experimental_rerun()
    
    def render_main_content(self):
        """Render main content area"""
        # Create tabs
        tab1, tab2, tab3, tab4 = st.tabs([
            "🎯 Live Detection", 
            "📊 Performance", 
            "🔧 System Status", 
            "📋 Logs & Alerts"
        ])
        
        with tab1:
            self.render_detection_tab()
        
        with tab2:
            self.render_performance_tab()
        
        with tab3:
            self.render_status_tab()
        
        with tab4:
            self.render_logs_tab()
    
    def render_detection_tab(self):
        """Render live detection tab"""
        st.header("🎯 Live Acoustic Detection")
        
        if not st.session_state.system_running:
            st.warning("⚠️ System not running. Please start the system from the sidebar.")
            return
        
        # Real-time metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            detection_rate = len(st.session_state.detection_history) / max(1, (datetime.now() - st.session_state.last_update).total_seconds()) * 60
            st.metric("Detection Rate", f"{detection_rate:.1f}/min", delta="📈")
        
        with col2:
            if st.session_state.performance_history:
                avg_latency = np.mean([p['latency_ms'] for p in st.session_state.performance_history[-10:]])
                st.metric("Avg Latency", f"{avg_latency:.1f}ms", delta=f"{avg_latency-100:.1f}ms")
            else:
                st.metric("Avg Latency", "N/A")
        
        with col3:
            anomaly_count = sum(1 for d in st.session_state.detection_history if d['is_anomaly'])
            st.metric("Anomalies Detected", str(anomaly_count), delta="🚨")
        
        with col4:
            if st.session_state.system_running:
                uptime = datetime.now() - st.session_state.last_update
                st.metric("System Uptime", f"{uptime.total_seconds():.0f}s")
            else:
                st.metric("System Uptime", "0s")
        
        # Live classification display
        st.subheader("🔴 Live Classification Results")
        
        if st.session_state.detection_history:
            # Show recent detections
            recent_detections = st.session_state.detection_history[-5:]
            
            for detection in reversed(recent_detections):
                timestamp = detection['timestamp'].strftime("%H:%M:%S")
                
                if detection['is_anomaly']:
                    st.error(f"🚨 **ANOMALY DETECTED** at {timestamp}")
                    st.write(f"**Classification:** {detection['class_name']}")
                    st.write(f"**Confidence:** {detection['confidence']:.2%}")
                    st.write(f"**Sensor:** {detection['sensor_id']}")
                    st.write(f"**Inference Time:** {detection['inference_time_ms']:.1f}ms")
                else:
                    st.success(f"✅ **NORMAL** at {timestamp}")
                    st.write(f"**Confidence:** {detection['confidence']:.2%}")
                    st.write(f"**Sensor:** {detection['sensor_id']}")
                
                st.divider()
        else:
            st.info("No detections yet. Waiting for audio data...")
        
        # Live spectrogram visualization (simulated)
        st.subheader("📊 Live Audio Spectrogram")
        
        if st.session_state.detection_history:
            # Generate simulated spectrogram data
            freq_bins = 128
            time_bins = 94
            
            # Create realistic spectrogram pattern
            frequencies = np.linspace(0, 24000, freq_bins)  # 0-24kHz
            times = np.linspace(0, 1, time_bins)  # 1 second
            
            # Generate base ambient noise pattern
            spectrogram_data = np.random.exponential(0.3, (freq_bins, time_bins))
            
            # Add frequency-dependent attenuation (higher frequencies attenuated)
            freq_attenuation = np.exp(-frequencies / 8000)
            spectrogram_data = spectrogram_data * freq_attenuation[:, np.newaxis]
            
            # If recent anomaly, add characteristic patterns
            recent_anomaly = any(d['is_anomaly'] for d in st.session_state.detection_history[-3:])
            if recent_anomaly:
                # Add drone-like signature (tonal component)
                drone_freq_idx = int(1500 * freq_bins / 24000)  # 1500 Hz
                spectrogram_data[drone_freq_idx-2:drone_freq_idx+3, :] *= 3
                
                # Add modulation
                modulation = 1 + 0.5 * np.sin(2 * np.pi * 5 * times)  # 5Hz modulation
                spectrogram_data[drone_freq_idx-2:drone_freq_idx+3, :] *= modulation
            
            # Convert to dB scale
            spectrogram_db = 10 * np.log10(spectrogram_data + 1e-10)
            
            # Create plotly heatmap
            fig = go.Figure(data=go.Heatmap(
                z=spectrogram_db,
                x=times,
                y=frequencies,
                colorscale='Viridis',
                colorbar=dict(title="Amplitude (dB)")
            ))
            
            fig.update_layout(
                title="Real-time Audio Spectrogram",
                xaxis_title="Time (seconds)",
                yaxis_title="Frequency (Hz)",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No audio data to display spectrogram")
    
    def render_performance_tab(self):
        """Render performance monitoring tab"""
        st.header("📊 System Performance")
        
        if not st.session_state.performance_history:
            st.info("No performance data available. Start the system to see metrics.")
            return
        
        # Performance metrics
        recent_performance = st.session_state.performance_history[-100:]  # Last 100 measurements
        
        if recent_performance:
            latencies = [p['latency_ms'] for p in recent_performance]
            confidences = [p['confidence'] for p in recent_performance]
            timestamps = [p['timestamp'] for p in recent_performance]
            
            # Latency analysis
            st.subheader("⚡ Latency Performance")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Mean Latency", f"{np.mean(latencies):.1f}ms")
            with col2:
                st.metric("P95 Latency", f"{np.percentile(latencies, 95):.1f}ms")
            with col3:
                st.metric("Max Latency", f"{np.max(latencies):.1f}ms")
            with col4:
                exceeded = sum(1 for l in latencies if l > 100)
                compliance = (len(latencies) - exceeded) / len(latencies)
                st.metric("Compliance", f"{compliance:.1%}")
            
            # Latency trend chart
            fig_latency = go.Figure()
            fig_latency.add_trace(go.Scatter(
                x=timestamps,
                y=latencies,
                mode='lines+markers',
                name='Inference Latency',
                line=dict(color='blue', width=2)
            ))
            
            # Add threshold line
            fig_latency.add_hline(
                y=100, 
                line_dash="dash", 
                line_color="red",
                annotation_text="100ms Threshold"
            )
            
            fig_latency.update_layout(
                title="Inference Latency Over Time",
                xaxis_title="Time",
                yaxis_title="Latency (ms)",
                height=400
            )
            
            st.plotly_chart(fig_latency, use_container_width=True)
            
            # Confidence distribution
            st.subheader("🎯 Confidence Distribution")
            
            fig_conf = px.histogram(
                x=confidences,
                nbins=20,
                title="Prediction Confidence Distribution"
            )
            fig_conf.update_layout(
                xaxis_title="Confidence",
                yaxis_title="Count",
                height=300
            )
            
            st.plotly_chart(fig_conf, use_container_width=True)
    
    def render_status_tab(self):
        """Render system status tab"""
        st.header("🔧 System Status")
        
        if st.session_state.controller:
            try:
                status = st.session_state.controller.get_system_status()
                
                # Inference engine status
                st.subheader("🤖 Inference Engine")
                if status.get('inference_engine'):
                    engine_status = status['inference_engine']
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Running:**", engine_status.get('running', False))
                        st.write("**Model Loaded:**", engine_status.get('model_loaded', False))
                        if engine_status.get('model_info'):
                            st.write("**Framework:**", engine_status['model_info'].get('framework'))
                            st.write("**Model Type:**", engine_status['model_info'].get('model_type'))
                    
                    with col2:
                        perf_stats = engine_status.get('performance_stats', {})
                        if perf_stats:
                            st.write("**Avg Latency:**", f"{perf_stats.get('avg_inference_time_ms', 0):.1f}ms")
                            st.write("**Compliance Rate:**", f"{perf_stats.get('latency_compliance_rate', 0):.1%}")
                            st.write("**Total Inferences:**", perf_stats.get('total_inferences', 0))
                
                # Data pipeline status
                st.subheader("📡 Data Pipeline")
                if status.get('data_pipeline'):
                    pipeline_status = status['data_pipeline']
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Running:**", pipeline_status.get('running', False))
                        st.write("**Connected Sensors:**", pipeline_status.get('connected_sensors', 0))
                        st.write("**Sensor IDs:**", ", ".join(pipeline_status.get('sensors', [])))
                    
                    with col2:
                        st.write("**Raw Queue Size:**", pipeline_status.get('raw_queue_size', 0))
                        st.write("**Processed Queue Size:**", pipeline_status.get('processed_queue_size', 0))
                
                # Alert system status
                st.subheader("🚨 Alert System")
                if status.get('alert_system'):
                    alert_status = status['alert_system']
                    st.write("**Alert Threshold:**", f"{alert_status.get('alert_threshold', 0):.1%}")
                    st.write("**Cooldown Period:**", f"{alert_status.get('cooldown_seconds', 0)}s")
                    st.write("**Recent Alerts:**", len(st.session_state.alert_history))
                
            except Exception as e:
                st.error(f"Error getting system status: {e}")
        else:
            st.info("System not initialized")
    
    def render_logs_tab(self):
        """Render logs and alerts tab"""
        st.header("📋 System Logs & Alerts")
        
        # Alerts section
        st.subheader("🚨 Recent Alerts")
        if st.session_state.alert_history:
            alert_data = []
            for alert in st.session_state.alert_history[-20:]:  # Last 20 alerts
                alert_data.append({
                    'Time': alert['timestamp'].strftime('%H:%M:%S'),
                    'Sensor': alert['sensor_id'],
                    'Type': alert['class_name'],
                    'Confidence': f"{alert['confidence']:.2%}",
                    'Latency': f"{alert['inference_time_ms']:.1f}ms"
                })
            
            st.dataframe(pd.DataFrame(alert_data), use_container_width=True)
        else:
            st.info("No alerts recorded")
        
        # Detection history
        st.subheader("📊 Detection History")
        if st.session_state.detection_history:
            # Summary statistics
            total_detections = len(st.session_state.detection_history)
            anomaly_count = sum(1 for d in st.session_state.detection_history if d['is_anomaly'])
            normal_count = total_detections - anomaly_count
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Detections", total_detections)
            with col2:
                st.metric("Normal", normal_count)
            with col3:
                st.metric("Anomalies", anomaly_count)
            
            # Recent detections table
            recent_data = []
            for detection in st.session_state.detection_history[-50:]:  # Last 50 detections
                recent_data.append({
                    'Time': detection['timestamp'].strftime('%H:%M:%S'),
                    'Sensor': detection['sensor_id'],
                    'Classification': detection['class_name'],
                    'Confidence': f"{detection['confidence']:.2%}",
                    'Anomaly': "🚨" if detection['is_anomaly'] else "✅",
                    'Latency (ms)': f"{detection['inference_time_ms']:.1f}"
                })
            
            st.dataframe(pd.DataFrame(recent_data), use_container_width=True)
        else:
            st.info("No detection history available")
    
    def start_system(self):
        """Start the inference system"""
        try:
            with st.spinner("Starting system..."):
                # Create controller
                config = st.session_state.get('config', {})
                controller = create_inference_controller(config)
                
                # Setup components
                pipeline_config = config.get('data_pipeline', {})
                use_simulation = pipeline_config.get('use_simulation', True)
                controller.setup_data_pipeline(pipeline_config, use_simulation)
                
                model_config = config.get('model', {})
                controller.setup_model(model_config)
                
                # Add callbacks
                controller.add_alert_callback(self.on_alert)
                controller.inference_engine.add_result_callback(self.on_inference_result)
                
                # Start system (run in background)
                def start_async():
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    loop.run_until_complete(controller.start())
                
                start_thread = threading.Thread(target=start_async, daemon=True)
                start_thread.start()
                
                # Update session state
                st.session_state.controller = controller
                st.session_state.system_running = True
                st.session_state.last_update = datetime.now()
                
                st.success("✅ System started successfully!")
                time.sleep(1)
                st.experimental_rerun()
                
        except Exception as e:
            st.error(f"Failed to start system: {e}")
            logging.error(f"System start error: {e}")
    
    def stop_system(self):
        """Stop the inference system"""
        try:
            with st.spinner("Stopping system..."):
                if st.session_state.controller:
                    # Stop system (run in background)
                    def stop_async():
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                        loop.run_until_complete(st.session_state.controller.stop())
                    
                    stop_thread = threading.Thread(target=stop_async, daemon=True)
                    stop_thread.start()
                    stop_thread.join(timeout=3.0)
                
                # Update session state
                st.session_state.controller = None
                st.session_state.system_running = False
                
                st.success("✅ System stopped successfully!")
                time.sleep(1)
                st.experimental_rerun()
                
        except Exception as e:
            st.error(f"Failed to stop system: {e}")
            logging.error(f"System stop error: {e}")
    
    def on_inference_result(self, result: InferenceResult):
        """Callback for inference results"""
        # Add to detection history
        detection_data = {
            'timestamp': result.timestamp,
            'sensor_id': result.sensor_id,
            'class_name': result.class_name,
            'confidence': result.confidence,
            'is_anomaly': result.is_anomaly,
            'inference_time_ms': result.inference_time_ms
        }
        
        st.session_state.detection_history.append(detection_data)
        
        # Limit history size
        if len(st.session_state.detection_history) > 1000:
            st.session_state.detection_history = st.session_state.detection_history[-1000:]
        
        # Add to performance history
        performance_data = {
            'timestamp': result.timestamp,
            'latency_ms': result.inference_time_ms,
            'confidence': result.confidence,
            'is_anomaly': result.is_anomaly
        }
        
        st.session_state.performance_history.append(performance_data)
        
        # Limit performance history
        if len(st.session_state.performance_history) > 1000:
            st.session_state.performance_history = st.session_state.performance_history[-1000:]
    
    def on_alert(self, result: InferenceResult):
        """Callback for alerts"""
        alert_data = {
            'timestamp': result.timestamp,
            'sensor_id': result.sensor_id,
            'class_name': result.class_name,
            'confidence': result.confidence,
            'inference_time_ms': result.inference_time_ms
        }
        
        st.session_state.alert_history.append(alert_data)
        
        # Limit alert history
        if len(st.session_state.alert_history) > 100:
            st.session_state.alert_history = st.session_state.alert_history[-100:]
    
    def run(self):
        """Main application entry point"""
        self.render_header()
        self.render_sidebar()
        self.render_main_content()


def main():
    """Main function"""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Create and run GUI
    gui = StreamlitGUI()
    gui.run()


if __name__ == "__main__":
    main()