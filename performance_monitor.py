"""
Advanced Performance Monitoring and Live Logging System
for Real-time Underwater Acoustic Anomaly Detection

This module provides comprehensive performance monitoring, metrics collection,
live progress logging, and real-time dashboard capabilities for the acoustic
detection system with sub-100ms latency requirements.
"""

import time
import threading
import queue
import logging
import json
import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, asdict
from collections import deque, defaultdict
import psutil
import streamlit as st
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px


@dataclass
class PerformanceMetric:
    """Performance metric data structure"""
    timestamp: datetime
    metric_name: str
    metric_value: float
    metric_type: str  # 'latency', 'throughput', 'system', 'accuracy'
    component: str    # 'audio_source', 'processor', 'detector', 'gui'
    metadata: Dict[str, Any] = None


@dataclass
class SystemAlert:
    """System alert data structure"""
    timestamp: datetime
    severity: str     # 'info', 'warning', 'error', 'critical'
    component: str
    message: str
    metric_value: Optional[float] = None
    threshold: Optional[float] = None


class MetricsCollector:
    """Collects and aggregates performance metrics"""
    
    def __init__(self, max_history: int = 10000):
        self.max_history = max_history
        self.metrics_buffer = deque(maxlen=max_history)
        self.aggregated_stats = defaultdict(lambda: defaultdict(list))
        self.lock = threading.Lock()
        
    def add_metric(self, metric: PerformanceMetric):
        """Add a new performance metric"""
        with self.lock:
            self.metrics_buffer.append(metric)
            
            # Update aggregated statistics
            key = f"{metric.component}_{metric.metric_name}"
            self.aggregated_stats[key]['values'].append(metric.metric_value)
            self.aggregated_stats[key]['timestamps'].append(metric.timestamp)
            
            # Keep only recent data for aggregation
            if len(self.aggregated_stats[key]['values']) > 1000:
                self.aggregated_stats[key]['values'] = self.aggregated_stats[key]['values'][-1000:]
                self.aggregated_stats[key]['timestamps'] = self.aggregated_stats[key]['timestamps'][-1000:]
    
    def get_recent_metrics(self, minutes: int = 5) -> List[PerformanceMetric]:
        """Get metrics from the last N minutes"""
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        with self.lock:
            return [m for m in self.metrics_buffer if m.timestamp >= cutoff_time]
    
    def get_metric_statistics(self, component: str, metric_name: str, 
                            minutes: int = 5) -> Dict[str, float]:
        """Get statistical summary for a specific metric"""
        key = f"{component}_{metric_name}"
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        
        with self.lock:
            if key not in self.aggregated_stats:
                return {}
            
            values = []
            timestamps = self.aggregated_stats[key]['timestamps']
            metric_values = self.aggregated_stats[key]['values']
            
            for i, ts in enumerate(timestamps):
                if ts >= cutoff_time:
                    values.append(metric_values[i])
            
            if not values:
                return {}
            
            return {
                'mean': np.mean(values),
                'median': np.median(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'p95': np.percentile(values, 95),
                'p99': np.percentile(values, 99),
                'count': len(values)
            }


class LiveLogger:
    """Live progress logging with multiple output targets"""
    
    def __init__(self, log_level: str = "INFO"):
        self.log_queue = queue.Queue()
        self.log_handlers = []
        self.running = False
        self.log_thread = None
        
        # Setup main logger
        self.logger = logging.getLogger("UnderwaterAcousticSystem")
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(component)s - %(message)s'
        )
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # File handler
        log_file = Path("logs/acoustic_system.log")
        log_file.parent.mkdir(exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
        
        # Live log buffer for GUI
        self.live_logs = deque(maxlen=1000)
        self.live_lock = threading.Lock()
    
    def start(self):
        """Start the live logger"""
        self.running = True
        self.log_thread = threading.Thread(target=self._log_worker, daemon=True)
        self.log_thread.start()
    
    def stop(self):
        """Stop the live logger"""
        self.running = False
        if self.log_thread:
            self.log_thread.join(timeout=1.0)
    
    def log(self, level: str, message: str, component: str = "system", **kwargs):
        """Log a message with component information"""
        log_entry = {
            'timestamp': datetime.now(),
            'level': level.upper(),
            'message': message,
            'component': component,
            'metadata': kwargs
        }
        
        self.log_queue.put(log_entry)
    
    def _log_worker(self):
        """Background worker for processing log entries"""
        while self.running:
            try:
                log_entry = self.log_queue.get(timeout=0.1)
                
                # Add to live buffer
                with self.live_lock:
                    self.live_logs.append(log_entry)
                
                # Log through standard logger
                extra = {'component': log_entry['component']}
                log_func = getattr(self.logger, log_entry['level'].lower())
                log_func(log_entry['message'], extra=extra)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Logging error: {e}")
    
    def get_recent_logs(self, count: int = 100) -> List[Dict]:
        """Get recent log entries for live display"""
        with self.live_lock:
            return list(self.live_logs)[-count:]


class AlertManager:
    """Manages system alerts and notifications"""
    
    def __init__(self, metrics_collector: MetricsCollector):
        self.metrics_collector = metrics_collector
        self.alerts = deque(maxlen=1000)
        self.alert_rules = {}
        self.lock = threading.Lock()
        
        # Default alert rules
        self.setup_default_rules()
    
    def setup_default_rules(self):
        """Setup default alerting rules"""
        self.alert_rules = {
            'latency_critical': {
                'metric': 'inference_latency',
                'threshold': 100.0,  # 100ms threshold
                'operator': '>',
                'severity': 'critical',
                'message': 'Inference latency exceeded 100ms threshold'
            },
            'latency_warning': {
                'metric': 'inference_latency',
                'threshold': 80.0,   # 80ms warning
                'operator': '>',
                'severity': 'warning',
                'message': 'Inference latency approaching threshold'
            },
            'memory_usage': {
                'metric': 'memory_usage',
                'threshold': 85.0,   # 85% memory usage
                'operator': '>',
                'severity': 'warning',
                'message': 'High memory usage detected'
            },
            'cpu_usage': {
                'metric': 'cpu_usage',
                'threshold': 90.0,   # 90% CPU usage
                'operator': '>',
                'severity': 'warning',
                'message': 'High CPU usage detected'
            }
        }
    
    def check_alerts(self):
        """Check for alert conditions"""
        recent_metrics = self.metrics_collector.get_recent_metrics(minutes=1)
        
        for metric in recent_metrics:
            for rule_name, rule in self.alert_rules.items():
                if self._evaluate_rule(metric, rule):
                    alert = SystemAlert(
                        timestamp=metric.timestamp,
                        severity=rule['severity'],
                        component=metric.component,
                        message=rule['message'],
                        metric_value=metric.metric_value,
                        threshold=rule['threshold']
                    )
                    self._add_alert(alert)
    
    def _evaluate_rule(self, metric: PerformanceMetric, rule: Dict) -> bool:
        """Evaluate if a metric violates an alert rule"""
        if metric.metric_name != rule['metric']:
            return False
        
        operator = rule['operator']
        threshold = rule['threshold']
        value = metric.metric_value
        
        if operator == '>':
            return value > threshold
        elif operator == '<':
            return value < threshold
        elif operator == '==':
            return value == threshold
        elif operator == '>=':
            return value >= threshold
        elif operator == '<=':
            return value <= threshold
        
        return False
    
    def _add_alert(self, alert: SystemAlert):
        """Add a new alert"""
        with self.lock:
            self.alerts.append(alert)
    
    def get_recent_alerts(self, minutes: int = 10) -> List[SystemAlert]:
        """Get recent alerts"""
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        with self.lock:
            return [a for a in self.alerts if a.timestamp >= cutoff_time]


class SystemMonitor:
    """Monitors system resources and performance"""
    
    def __init__(self, metrics_collector: MetricsCollector, logger: LiveLogger):
        self.metrics_collector = metrics_collector
        self.logger = logger
        self.running = False
        self.monitor_thread = None
        self.monitor_interval = 1.0  # seconds
    
    def start(self):
        """Start system monitoring"""
        self.running = True
        self.monitor_thread = threading.Thread(target=self._monitor_worker, daemon=True)
        self.monitor_thread.start()
        self.logger.log("INFO", "System monitoring started", "system_monitor")
    
    def stop(self):
        """Stop system monitoring"""
        self.running = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1.0)
        self.logger.log("INFO", "System monitoring stopped", "system_monitor")
    
    def _monitor_worker(self):
        """Background worker for system monitoring"""
        while self.running:
            try:
                timestamp = datetime.now()
                
                # CPU usage
                cpu_percent = psutil.cpu_percent(interval=None)
                self.metrics_collector.add_metric(PerformanceMetric(
                    timestamp=timestamp,
                    metric_name="cpu_usage",
                    metric_value=cpu_percent,
                    metric_type="system",
                    component="system"
                ))
                
                # Memory usage
                memory = psutil.virtual_memory()
                self.metrics_collector.add_metric(PerformanceMetric(
                    timestamp=timestamp,
                    metric_name="memory_usage",
                    metric_value=memory.percent,
                    metric_type="system",
                    component="system"
                ))
                
                # Available memory
                self.metrics_collector.add_metric(PerformanceMetric(
                    timestamp=timestamp,
                    metric_name="memory_available",
                    metric_value=memory.available / (1024**3),  # GB
                    metric_type="system",
                    component="system"
                ))
                
                # Disk usage
                disk = psutil.disk_usage('/')
                self.metrics_collector.add_metric(PerformanceMetric(
                    timestamp=timestamp,
                    metric_name="disk_usage",
                    metric_value=(disk.used / disk.total) * 100,
                    metric_type="system",
                    component="system"
                ))
                
                time.sleep(self.monitor_interval)
                
            except Exception as e:
                self.logger.log("ERROR", f"System monitoring error: {e}", "system_monitor")
                time.sleep(self.monitor_interval)


class PerformanceDashboard:
    """Streamlit-based performance dashboard"""
    
    def __init__(self, metrics_collector: MetricsCollector, logger: LiveLogger, 
                 alert_manager: AlertManager):
        self.metrics_collector = metrics_collector
        self.logger = logger
        self.alert_manager = alert_manager
    
    def render(self):
        """Render the performance dashboard"""
        st.title("🌊 Underwater Acoustic Detection - Performance Monitor")
        
        # Sidebar controls
        with st.sidebar:
            st.header("Dashboard Controls")
            refresh_rate = st.selectbox("Refresh Rate", [1, 2, 5, 10], index=1)
            time_window = st.selectbox("Time Window (minutes)", [1, 5, 10, 30], index=1)
            
            # Auto-refresh
            if st.checkbox("Auto-refresh", value=True):
                time.sleep(refresh_rate)
                st.experimental_rerun()
        
        # Main dashboard
        self._render_alerts_section()
        self._render_latency_section(time_window)
        self._render_system_section(time_window)
        self._render_logs_section()
    
    def _render_alerts_section(self):
        """Render alerts section"""
        st.header("🚨 System Alerts")
        
        alerts = self.alert_manager.get_recent_alerts(minutes=10)
        
        if not alerts:
            st.success("No active alerts")
            return
        
        # Group alerts by severity
        alert_counts = defaultdict(int)
        for alert in alerts:
            alert_counts[alert.severity] += 1
        
        # Display alert summary
        cols = st.columns(4)
        with cols[0]:
            st.metric("Critical", alert_counts['critical'], 
                     delta=alert_counts['critical'] if alert_counts['critical'] > 0 else None)
        with cols[1]:
            st.metric("Warning", alert_counts['warning'],
                     delta=alert_counts['warning'] if alert_counts['warning'] > 0 else None)
        with cols[2]:
            st.metric("Error", alert_counts['error'],
                     delta=alert_counts['error'] if alert_counts['error'] > 0 else None)
        with cols[3]:
            st.metric("Info", alert_counts['info'],
                     delta=alert_counts['info'] if alert_counts['info'] > 0 else None)
        
        # Recent alerts table
        if alerts:
            alert_data = []
            for alert in alerts[-10:]:  # Show last 10 alerts
                alert_data.append({
                    'Time': alert.timestamp.strftime('%H:%M:%S'),
                    'Severity': alert.severity.upper(),
                    'Component': alert.component,
                    'Message': alert.message,
                    'Value': f"{alert.metric_value:.2f}" if alert.metric_value else "N/A"
                })
            
            st.dataframe(pd.DataFrame(alert_data), use_container_width=True)
    
    def _render_latency_section(self, time_window: int):
        """Render latency monitoring section"""
        st.header("⚡ Latency Performance")
        
        # Get latency metrics
        latency_stats = self.metrics_collector.get_metric_statistics(
            "detector", "inference_latency", minutes=time_window
        )
        
        if not latency_stats:
            st.info("No latency data available")
            return
        
        # Latency metrics display
        cols = st.columns(4)
        with cols[0]:
            st.metric("Mean Latency", f"{latency_stats['mean']:.1f}ms",
                     delta=f"{latency_stats['mean'] - 50:.1f}ms")
        with cols[1]:
            st.metric("P95 Latency", f"{latency_stats['p95']:.1f}ms",
                     delta=f"{latency_stats['p95'] - 80:.1f}ms")
        with cols[2]:
            st.metric("P99 Latency", f"{latency_stats['p99']:.1f}ms",
                     delta=f"{latency_stats['p99'] - 90:.1f}ms")
        with cols[3]:
            st.metric("Max Latency", f"{latency_stats['max']:.1f}ms",
                     delta=f"{latency_stats['max'] - 100:.1f}ms")
        
        # Latency trend chart
        recent_metrics = self.metrics_collector.get_recent_metrics(minutes=time_window)
        latency_metrics = [m for m in recent_metrics if m.metric_name == "inference_latency"]
        
        if latency_metrics:
            timestamps = [m.timestamp for m in latency_metrics]
            values = [m.metric_value for m in latency_metrics]
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=timestamps, y=values,
                mode='lines+markers',
                name='Inference Latency',
                line=dict(color='blue')
            ))
            
            # Add threshold line
            fig.add_hline(y=100, line_dash="dash", line_color="red",
                         annotation_text="100ms Threshold")
            
            fig.update_layout(
                title="Inference Latency Over Time",
                xaxis_title="Time",
                yaxis_title="Latency (ms)",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    def _render_system_section(self, time_window: int):
        """Render system resource monitoring section"""
        st.header("💻 System Resources")
        
        # Get system metrics
        cpu_stats = self.metrics_collector.get_metric_statistics(
            "system", "cpu_usage", minutes=time_window
        )
        memory_stats = self.metrics_collector.get_metric_statistics(
            "system", "memory_usage", minutes=time_window
        )
        
        if cpu_stats and memory_stats:
            cols = st.columns(2)
            with cols[0]:
                st.metric("CPU Usage", f"{cpu_stats['mean']:.1f}%",
                         delta=f"{cpu_stats['mean'] - 50:.1f}%")
            with cols[1]:
                st.metric("Memory Usage", f"{memory_stats['mean']:.1f}%",
                         delta=f"{memory_stats['mean'] - 50:.1f}%")
        
        # System resource charts
        recent_metrics = self.metrics_collector.get_recent_metrics(minutes=time_window)
        
        # CPU and memory chart
        cpu_metrics = [m for m in recent_metrics if m.metric_name == "cpu_usage"]
        memory_metrics = [m for m in recent_metrics if m.metric_name == "memory_usage"]
        
        if cpu_metrics and memory_metrics:
            fig = go.Figure()
            
            # CPU line
            cpu_times = [m.timestamp for m in cpu_metrics]
            cpu_values = [m.metric_value for m in cpu_metrics]
            fig.add_trace(go.Scatter(
                x=cpu_times, y=cpu_values,
                mode='lines',
                name='CPU Usage (%)',
                line=dict(color='red')
            ))
            
            # Memory line
            memory_times = [m.timestamp for m in memory_metrics]
            memory_values = [m.metric_value for m in memory_metrics]
            fig.add_trace(go.Scatter(
                x=memory_times, y=memory_values,
                mode='lines',
                name='Memory Usage (%)',
                line=dict(color='green')
            ))
            
            fig.update_layout(
                title="System Resource Usage",
                xaxis_title="Time",
                yaxis_title="Usage (%)",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    def _render_logs_section(self):
        """Render live logs section"""
        st.header("📋 Live System Logs")
        
        # Log level filter
        log_levels = st.multiselect(
            "Filter by log level",
            ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
            default=["INFO", "WARNING", "ERROR", "CRITICAL"]
        )
        
        # Get recent logs
        logs = self.logger.get_recent_logs(count=50)
        
        if not logs:
            st.info("No logs available")
            return
        
        # Filter logs
        filtered_logs = [log for log in logs if log['level'] in log_levels]
        
        # Display logs
        log_container = st.container()
        with log_container:
            for log in reversed(filtered_logs[-20:]):  # Show last 20 logs
                timestamp = log['timestamp'].strftime('%H:%M:%S')
                level = log['level']
                component = log['component']
                message = log['message']
                
                # Color code by level
                if level == "ERROR" or level == "CRITICAL":
                    st.error(f"[{timestamp}] {component}: {message}")
                elif level == "WARNING":
                    st.warning(f"[{timestamp}] {component}: {message}")
                else:
                    st.info(f"[{timestamp}] {component}: {message}")


# Utility functions for integration
def create_performance_monitoring_system() -> Dict[str, Any]:
    """Create and configure the complete performance monitoring system"""
    
    # Initialize components
    metrics_collector = MetricsCollector()
    logger = LiveLogger()
    alert_manager = AlertManager(metrics_collector)
    system_monitor = SystemMonitor(metrics_collector, logger)
    dashboard = PerformanceDashboard(metrics_collector, logger, alert_manager)
    
    # Start background services
    logger.start()
    system_monitor.start()
    
    return {
        'metrics_collector': metrics_collector,
        'logger': logger,
        'alert_manager': alert_manager,
        'system_monitor': system_monitor,
        'dashboard': dashboard
    }


def stop_performance_monitoring(monitoring_system: Dict[str, Any]):
    """Stop all performance monitoring services"""
    monitoring_system['system_monitor'].stop()
    monitoring_system['logger'].stop()


# Performance decorator for function timing
def monitor_performance(component: str, metric_name: str = "execution_time"):
    """Decorator to monitor function performance"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                execution_time = (time.time() - start_time) * 1000  # ms
                
                # Get metrics collector from session state or global
                if hasattr(st, 'session_state') and 'monitoring_system' in st.session_state:
                    metrics_collector = st.session_state.monitoring_system['metrics_collector']
                    metrics_collector.add_metric(PerformanceMetric(
                        timestamp=datetime.now(),
                        metric_name=metric_name,
                        metric_value=execution_time,
                        metric_type="latency",
                        component=component
                    ))
                
                return result
            except Exception as e:
                # Log error
                if hasattr(st, 'session_state') and 'monitoring_system' in st.session_state:
                    logger = st.session_state.monitoring_system['logger']
                    logger.log("ERROR", f"Function {func.__name__} failed: {e}", component)
                raise
        return wrapper
    return decorator