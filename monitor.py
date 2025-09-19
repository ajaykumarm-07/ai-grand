"""
Performance Monitoring and Logging System
for Real-time Underwater Acoustic Anomaly Detection

This module provides comprehensive performance tracking, system monitoring,
and logging capabilities for the underwater acoustic detection system.
"""

import time
import threading
import psutil
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from collections import deque, defaultdict
import json
from pathlib import Path


@dataclass
class PerformanceMetric:
    """Performance metric data point"""
    timestamp: datetime
    metric_name: str
    metric_value: float
    component: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SystemAlert:
    """System alert data point"""
    timestamp: datetime
    level: str  # 'info', 'warning', 'error', 'critical'
    component: str
    message: str
    metric_value: Optional[float] = None
    threshold: Optional[float] = None


class PerformanceTracker:
    """Tracks performance metrics and system resources"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.target_latency_ms = config.get('target_latency_ms', 100)
        self.track_system_resources = config.get('track_system_resources', True)
        
        # Metric storage
        self.metrics = deque(maxlen=config.get('max_metrics_history', 10000))
        self.alerts = deque(maxlen=config.get('max_alerts_history', 1000))
        
        # Performance statistics
        self.inference_times = deque(maxlen=1000)
        self.confidence_scores = deque(maxlen=1000)
        self.anomaly_counts = {'normal': 0, 'anomaly': 0}
        
        # System monitoring
        self.system_monitor_thread = None
        self.running = False
        self.monitor_interval = config.get('monitor_interval_seconds', 1.0)
        
        # Alert callbacks
        self.alert_callbacks: List[Callable[[SystemAlert], None]] = []
        
        # Thread safety
        self.lock = threading.Lock()
        
        logging.info(f"PerformanceTracker initialized with target latency {self.target_latency_ms}ms")
    
    def add_alert_callback(self, callback: Callable[[SystemAlert], None]):
        """Add callback for alerts"""
        self.alert_callbacks.append(callback)
    
    def track_inference(self, latency_ms: float, confidence: float, is_anomaly: bool):
        """Track inference performance"""
        timestamp = datetime.now()
        
        with self.lock:
            # Store raw metrics
            self.inference_times.append(latency_ms)
            self.confidence_scores.append(confidence)
            
            # Update anomaly counts
            if is_anomaly:
                self.anomaly_counts['anomaly'] += 1
            else:
                self.anomaly_counts['normal'] += 1
            
            # Add performance metrics
            self.metrics.append(PerformanceMetric(
                timestamp=timestamp,
                metric_name='inference_latency',
                metric_value=latency_ms,
                component='inference_engine',
                metadata={'confidence': confidence, 'is_anomaly': is_anomaly}
            ))
            
            self.metrics.append(PerformanceMetric(
                timestamp=timestamp,
                metric_name='confidence_score',
                metric_value=confidence,
                component='inference_engine',
                metadata={'latency_ms': latency_ms, 'is_anomaly': is_anomaly}
            ))
            
            # Check for performance alerts
            self._check_performance_alerts(latency_ms, confidence, is_anomaly)
    
    def _check_performance_alerts(self, latency_ms: float, confidence: float, is_anomaly: bool):
        """Check for performance-related alerts"""
        timestamp = datetime.now()
        
        # Latency alerts
        if latency_ms > self.target_latency_ms:
            severity = 'critical' if latency_ms > self.target_latency_ms * 1.5 else 'warning'
            alert = SystemAlert(
                timestamp=timestamp,
                level=severity,
                component='inference_engine',
                message=f'Inference latency exceeded target: {latency_ms:.1f}ms > {self.target_latency_ms}ms',
                metric_value=latency_ms,
                threshold=self.target_latency_ms
            )
            self._add_alert(alert)
        
        # Low confidence alerts
        if confidence < 0.6:
            alert = SystemAlert(
                timestamp=timestamp,
                level='warning',
                component='inference_engine',
                message=f'Low confidence prediction: {confidence:.2%}',
                metric_value=confidence,
                threshold=0.6
            )
            self._add_alert(alert)
        
        # High anomaly rate alerts
        if len(self.inference_times) >= 10:
            recent_anomalies = sum(1 for _ in range(min(10, len(self.confidence_scores))))
            anomaly_rate = recent_anomalies / 10
            
            if anomaly_rate > 0.5:  # More than 50% anomalies in last 10 predictions
                alert = SystemAlert(
                    timestamp=timestamp,
                    level='warning',
                    component='inference_engine',
                    message=f'High anomaly detection rate: {anomaly_rate:.1%}',
                    metric_value=anomaly_rate,
                    threshold=0.5
                )
                self._add_alert(alert)
    
    def _add_alert(self, alert: SystemAlert):
        """Add alert and trigger callbacks"""
        with self.lock:
            self.alerts.append(alert)
        
        # Log alert
        log_level = getattr(logging, alert.level.upper())
        logging.log(log_level, f"[{alert.component}] {alert.message}")
        
        # Trigger callbacks
        for callback in self.alert_callbacks:
            try:
                callback(alert)
            except Exception as e:
                logging.error(f"Error in alert callback: {e}")
    
    def _system_monitor_worker(self):
        """Background worker for system resource monitoring"""
        logging.info("System monitoring started")
        
        while self.running:
            try:
                timestamp = datetime.now()
                
                # CPU usage
                cpu_percent = psutil.cpu_percent(interval=None)
                self.metrics.append(PerformanceMetric(
                    timestamp=timestamp,
                    metric_name='cpu_usage',
                    metric_value=cpu_percent,
                    component='system'
                ))
                
                # Memory usage
                memory = psutil.virtual_memory()
                self.metrics.append(PerformanceMetric(
                    timestamp=timestamp,
                    metric_name='memory_usage',
                    metric_value=memory.percent,
                    component='system'
                ))
                
                self.metrics.append(PerformanceMetric(
                    timestamp=timestamp,
                    metric_name='memory_available_gb',
                    metric_value=memory.available / (1024**3),
                    component='system'
                ))
                
                # Disk usage
                disk = psutil.disk_usage('/')
                disk_percent = (disk.used / disk.total) * 100
                self.metrics.append(PerformanceMetric(
                    timestamp=timestamp,
                    metric_name='disk_usage',
                    metric_value=disk_percent,
                    component='system'
                ))
                
                # Check system alerts
                if cpu_percent > 90:
                    alert = SystemAlert(
                        timestamp=timestamp,
                        level='warning',
                        component='system',
                        message=f'High CPU usage: {cpu_percent:.1f}%',
                        metric_value=cpu_percent,
                        threshold=90.0
                    )
                    self._add_alert(alert)
                
                if memory.percent > 85:
                    alert = SystemAlert(
                        timestamp=timestamp,
                        level='warning',
                        component='system',
                        message=f'High memory usage: {memory.percent:.1f}%',
                        metric_value=memory.percent,
                        threshold=85.0
                    )
                    self._add_alert(alert)
                
                time.sleep(self.monitor_interval)
                
            except Exception as e:
                logging.error(f"Error in system monitoring: {e}")
                time.sleep(self.monitor_interval)
        
        logging.info("System monitoring stopped")
    
    def start(self):
        """Start performance tracking"""
        if self.running:
            return
        
        self.running = True
        
        if self.track_system_resources:
            self.system_monitor_thread = threading.Thread(
                target=self._system_monitor_worker, 
                daemon=True
            )
            self.system_monitor_thread.start()
        
        logging.info("Performance tracking started")
    
    def stop(self):
        """Stop performance tracking"""
        if not self.running:
            return
        
        self.running = False
        
        if self.system_monitor_thread:
            self.system_monitor_thread.join(timeout=2.0)
        
        logging.info("Performance tracking stopped")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        with self.lock:
            stats = {}
            
            # Inference statistics
            if self.inference_times:
                latencies = list(self.inference_times)
                stats.update({
                    'inference_latency': {
                        'mean_ms': np.mean(latencies),
                        'median_ms': np.median(latencies),
                        'p95_ms': np.percentile(latencies, 95),
                        'p99_ms': np.percentile(latencies, 99),
                        'min_ms': np.min(latencies),
                        'max_ms': np.max(latencies),
                        'count': len(latencies),
                        'target_ms': self.target_latency_ms
                    }
                })
                
                # Latency compliance
                exceeded = sum(1 for l in latencies if l > self.target_latency_ms)
                stats['latency_compliance_rate'] = (len(latencies) - exceeded) / len(latencies)
            
            # Confidence statistics
            if self.confidence_scores:
                confidences = list(self.confidence_scores)
                stats.update({
                    'confidence_scores': {
                        'mean': np.mean(confidences),
                        'median': np.median(confidences),
                        'min': np.min(confidences),
                        'max': np.max(confidences),
                        'std': np.std(confidences)
                    }
                })
            
            # Anomaly statistics
            total_detections = sum(self.anomaly_counts.values())
            if total_detections > 0:
                stats.update({
                    'anomaly_detection': {
                        'total_detections': total_detections,
                        'normal_count': self.anomaly_counts['normal'],
                        'anomaly_count': self.anomaly_counts['anomaly'],
                        'anomaly_rate': self.anomaly_counts['anomaly'] / total_detections
                    }
                })
            
            # Recent alerts
            recent_alerts = [a for a in self.alerts if a.timestamp > datetime.now() - timedelta(minutes=10)]
            stats['recent_alerts'] = {
                'total': len(recent_alerts),
                'by_level': defaultdict(int)
            }
            for alert in recent_alerts:
                stats['recent_alerts']['by_level'][alert.level] += 1
            
            return stats
    
    def get_recent_metrics(self, minutes: int = 5) -> List[PerformanceMetric]:
        """Get recent metrics"""
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        with self.lock:
            return [m for m in self.metrics if m.timestamp >= cutoff_time]
    
    def get_recent_alerts(self, minutes: int = 10) -> List[SystemAlert]:
        """Get recent alerts"""
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        with self.lock:
            return [a for a in self.alerts if a.timestamp >= cutoff_time]
    
    def export_metrics(self, filepath: str):
        """Export metrics to JSON file"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with self.lock:
            export_data = {
                'export_timestamp': datetime.now().isoformat(),
                'config': self.config,
                'statistics': self.get_stats(),
                'metrics': [
                    {
                        'timestamp': m.timestamp.isoformat(),
                        'metric_name': m.metric_name,
                        'metric_value': m.metric_value,
                        'component': m.component,
                        'metadata': m.metadata
                    }
                    for m in self.metrics
                ],
                'alerts': [
                    {
                        'timestamp': a.timestamp.isoformat(),
                        'level': a.level,
                        'component': a.component,
                        'message': a.message,
                        'metric_value': a.metric_value,
                        'threshold': a.threshold
                    }
                    for a in self.alerts
                ]
            }
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        logging.info(f"Metrics exported to {filepath}")


class LogManager:
    """Enhanced logging manager for the acoustic detection system"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.log_level = config.get('log_level', 'INFO')
        self.log_file = config.get('log_file', 'logs/acoustic_system.log')
        self.max_log_files = config.get('max_log_files', 5)
        self.max_log_size_mb = config.get('max_log_size_mb', 10)
        
        # Create logs directory
        log_path = Path(self.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self.setup_logging()
        
        logging.info("LogManager initialized")
    
    def setup_logging(self):
        """Setup logging configuration"""
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
        
        # Remove existing handlers
        root_logger = logging.getLogger()
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, self.log_level))
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)
        
        # File handler with rotation
        from logging.handlers import RotatingFileHandler
        file_handler = RotatingFileHandler(
            self.log_file,
            maxBytes=self.max_log_size_mb * 1024 * 1024,
            backupCount=self.max_log_files
        )
        file_handler.setLevel(getattr(logging, self.log_level))
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
        
        # Set root logger level
        root_logger.setLevel(getattr(logging, self.log_level))
        
        logging.info("Logging system configured")
    
    def log_system_event(self, level: str, component: str, message: str, **kwargs):
        """Log system event with component information"""
        logger = logging.getLogger(f"acoustic_system.{component}")
        log_func = getattr(logger, level.lower())
        
        if kwargs:
            metadata_str = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
            message = f"{message} | {metadata_str}"
        
        log_func(message)
    
    def log_performance_event(self, component: str, metric: str, value: float, **kwargs):
        """Log performance-related events"""
        self.log_system_event(
            'INFO', 
            f"{component}.performance", 
            f"{metric}={value}",
            **kwargs
        )
    
    def log_alert(self, alert: SystemAlert):
        """Log system alert"""
        self.log_system_event(
            alert.level.upper(),
            alert.component,
            alert.message,
            metric_value=alert.metric_value,
            threshold=alert.threshold
        )


def create_performance_tracker(config: Dict[str, Any]) -> PerformanceTracker:
    """Create performance tracker with configuration"""
    return PerformanceTracker(config)


def create_log_manager(config: Dict[str, Any]) -> LogManager:
    """Create log manager with configuration"""
    return LogManager(config)


def setup_monitoring_system(config: Dict[str, Any]) -> Dict[str, Any]:
    """Setup complete monitoring system"""
    # Create components
    performance_tracker = create_performance_tracker(config.get('performance', {}))
    log_manager = create_log_manager(config.get('logging', {}))
    
    # Connect alert logging
    performance_tracker.add_alert_callback(log_manager.log_alert)
    
    # Start monitoring
    performance_tracker.start()
    
    logging.info("Monitoring system setup complete")
    
    return {
        'performance_tracker': performance_tracker,
        'log_manager': log_manager
    }


# Example usage and testing
def test_performance_tracker():
    """Test performance tracking functionality"""
    config = {
        'target_latency_ms': 100,
        'track_system_resources': True,
        'monitor_interval_seconds': 1.0
    }
    
    tracker = create_performance_tracker(config)
    
    # Add test alert callback
    def test_alert_callback(alert: SystemAlert):
        print(f"ALERT: [{alert.level}] {alert.component}: {alert.message}")
    
    tracker.add_alert_callback(test_alert_callback)
    
    # Start tracking
    tracker.start()
    
    # Simulate some inference events
    for i in range(20):
        latency = np.random.normal(80, 20)  # Some will exceed 100ms
        confidence = np.random.uniform(0.5, 0.95)
        is_anomaly = np.random.random() < 0.2
        
        tracker.track_inference(latency, confidence, is_anomaly)
        time.sleep(0.1)
    
    # Get statistics
    stats = tracker.get_stats()
    print(f"Performance statistics: {json.dumps(stats, indent=2, default=str)}")
    
    # Export metrics
    tracker.export_metrics("test_metrics.json")
    
    # Stop tracking
    tracker.stop()


if __name__ == "__main__":
    # Setup basic logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Run test
    test_performance_tracker()