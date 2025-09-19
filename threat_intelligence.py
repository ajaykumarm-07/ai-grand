"""
Threat Intelligence and Predictive Analytics Module

This module provides threat intelligence collection, analysis, and predictive
capabilities for maritime security operations.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
import json
import sqlite3
from collections import defaultdict

from sensor_fusion import FusedDetection


@dataclass
class ThreatIntelligence:
    """Threat intelligence data structure"""
    threat_id: str
    timestamp: datetime
    threat_type: str
    location: Tuple[float, float, float]
    confidence: float
    severity: str
    source: str
    evidence: Dict[str, Any]


@dataclass
class ThreatPattern:
    """Identified threat pattern"""
    pattern_id: str
    pattern_type: str
    frequency: int
    locations: List[Tuple[float, float, float]]
    time_windows: List[Tuple[datetime, datetime]]
    confidence: float
    description: str


@dataclass
class RiskAssessment:
    """Risk assessment result"""
    assessment_id: str
    timestamp: datetime
    location: Tuple[float, float, float]
    risk_level: str
    risk_score: float
    contributing_factors: List[str]
    recommendations: List[str]


class ThreatDatabase:
    """Database for storing and querying threat intelligence"""
    
    def __init__(self, db_path: str = "threat_intelligence.db"):
        self.db_path = db_path
        self.connection = None
        self._initialize_database()
    
    def _initialize_database(self):
        """Initialize database tables"""
        self.connection = sqlite3.connect(self.db_path, check_same_thread=False)
        cursor = self.connection.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS threats (
                threat_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                threat_type TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                depth REAL NOT NULL,
                confidence REAL NOT NULL,
                severity TEXT NOT NULL,
                source TEXT NOT NULL,
                evidence TEXT
            )
        ''')
        self.connection.commit()
    
    def store_threat(self, threat: ThreatIntelligence):
        """Store threat intelligence"""
        cursor = self.connection.cursor()
        cursor.execute('''
            INSERT OR REPLACE INTO threats 
            (threat_id, timestamp, threat_type, latitude, longitude, depth,
             confidence, severity, source, evidence)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            threat.threat_id,
            threat.timestamp.isoformat(),
            threat.threat_type,
            threat.location[0], threat.location[1], threat.location[2],
            threat.confidence,
            threat.severity,
            threat.source,
            json.dumps(threat.evidence)
        ))
        self.connection.commit()
    
    def query_threats(self, start_time: datetime = None, end_time: datetime = None,
                     location: Tuple[float, float] = None, radius_km: float = None) -> List[ThreatIntelligence]:
        """Query threats with filters"""
        cursor = self.connection.cursor()
        query = "SELECT * FROM threats WHERE 1=1"
        params = []
        
        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time.isoformat())
        
        if end_time:
            query += " AND timestamp <= ?"
            params.append(end_time.isoformat())
        
        if location and radius_km:
            lat_range = radius_km / 111.0
            lon_range = radius_km / (111.0 * np.cos(np.radians(location[0])))
            query += " AND latitude BETWEEN ? AND ? AND longitude BETWEEN ? AND ?"
            params.extend([
                location[0] - lat_range, location[0] + lat_range,
                location[1] - lon_range, location[1] + lon_range
            ])
        
        cursor.execute(query, params)
        rows = cursor.fetchall()
        
        threats = []
        for row in rows:
            threat = ThreatIntelligence(
                threat_id=row[0],
                timestamp=datetime.fromisoformat(row[1]),
                threat_type=row[2],
                location=(row[3], row[4], row[5]),
                confidence=row[6],
                severity=row[7],
                source=row[8],
                evidence=json.loads(row[9]) if row[9] else {}
            )
            threats.append(threat)
        
        return threats


class PatternAnalyzer:
    """Analyzes threat patterns and trends"""
    
    def __init__(self, threat_db: ThreatDatabase):
        self.threat_db = threat_db
        self.patterns = []
    
    def analyze_temporal_patterns(self, days_back: int = 30) -> List[ThreatPattern]:
        """Analyze temporal patterns"""
        end_time = datetime.now()
        start_time = end_time - timedelta(days=days_back)
        threats = self.threat_db.query_threats(start_time=start_time, end_time=end_time)
        
        if len(threats) < 5:
            return []
        
        patterns = []
        
        # Hourly patterns
        hourly_counts = defaultdict(int)
        for threat in threats:
            hourly_counts[threat.timestamp.hour] += 1
        
        peak_hours = sorted(hourly_counts.items(), key=lambda x: x[1], reverse=True)[:2]
        if peak_hours[0][1] >= 3:
            patterns.append(ThreatPattern(
                pattern_id=f"temporal_{datetime.now().timestamp()}",
                pattern_type="temporal_hourly",
                frequency=peak_hours[0][1],
                locations=[],
                time_windows=[(datetime.now().replace(hour=peak_hours[0][0], minute=0, second=0),
                             datetime.now().replace(hour=peak_hours[0][0]+1, minute=0, second=0))],
                confidence=0.7,
                description=f"Peak activity during hour {peak_hours[0][0]}:00"
            ))
        
        return patterns
    
    def analyze_spatial_patterns(self, days_back: int = 30) -> List[ThreatPattern]:
        """Analyze spatial patterns"""
        end_time = datetime.now()
        start_time = end_time - timedelta(days=days_back)
        threats = self.threat_db.query_threats(start_time=start_time, end_time=end_time)
        
        patterns = []
        
        # Simple grid clustering
        grid_size = 0.01  # ~1km
        location_clusters = defaultdict(list)
        
        for threat in threats:
            grid_lat = round(threat.location[0] / grid_size) * grid_size
            grid_lon = round(threat.location[1] / grid_size) * grid_size
            location_clusters[(grid_lat, grid_lon)].append(threat)
        
        for location, cluster_threats in location_clusters.items():
            if len(cluster_threats) >= 3:
                patterns.append(ThreatPattern(
                    pattern_id=f"spatial_{datetime.now().timestamp()}_{hash(location)}",
                    pattern_type="spatial_cluster",
                    frequency=len(cluster_threats),
                    locations=[location + (0.0,)],
                    time_windows=[],
                    confidence=0.8,
                    description=f"Hotspot at {location[0]:.3f}, {location[1]:.3f} ({len(cluster_threats)} incidents)"
                ))
        
        return patterns
    
    def update_patterns(self):
        """Update all patterns"""
        new_patterns = []
        new_patterns.extend(self.analyze_temporal_patterns())
        new_patterns.extend(self.analyze_spatial_patterns())
        self.patterns = new_patterns
        return new_patterns


class RiskPredictor:
    """Predictive risk assessment"""
    
    def __init__(self, threat_db: ThreatDatabase, pattern_analyzer: PatternAnalyzer):
        self.threat_db = threat_db
        self.pattern_analyzer = pattern_analyzer
    
    def assess_risk(self, location: Tuple[float, float, float], 
                   timestamp: datetime = None) -> RiskAssessment:
        """Perform risk assessment"""
        if timestamp is None:
            timestamp = datetime.now()
        
        # Temporal risk
        hour_risk = 0.3 if 22 <= timestamp.hour or timestamp.hour <= 6 else 0.1
        
        # Spatial risk
        recent_threats = self.threat_db.query_threats(
            location=(location[0], location[1]),
            radius_km=5.0,
            start_time=timestamp - timedelta(days=7)
        )
        spatial_risk = min(len(recent_threats) * 0.1, 0.5)
        
        # Pattern risk
        pattern_risk = 0.0
        for pattern in self.pattern_analyzer.patterns:
            if pattern.pattern_type == 'spatial_cluster':
                for pattern_loc in pattern.locations:
                    distance = self._calculate_distance(location[:2], pattern_loc[:2])
                    if distance < 2000:
                        pattern_risk += 0.2 * pattern.confidence
        
        # Environmental risk
        depth = abs(location[2])
        if depth < 10:
            env_risk = 0.3
        elif depth < 200:
            env_risk = 0.4
        else:
            env_risk = 0.1
        
        # Combine risks
        total_risk = min(hour_risk + spatial_risk + pattern_risk + env_risk, 1.0)
        
        # Determine risk level
        if total_risk >= 0.8:
            risk_level = 'very_high'
        elif total_risk >= 0.6:
            risk_level = 'high'
        elif total_risk >= 0.4:
            risk_level = 'medium'
        else:
            risk_level = 'low'
        
        # Generate recommendations
        recommendations = []
        if risk_level in ['high', 'very_high']:
            recommendations.extend(['Increase patrol frequency', 'Deploy additional sensors'])
        else:
            recommendations.append('Maintain standard monitoring')
        
        return RiskAssessment(
            assessment_id=f"risk_{timestamp.timestamp()}",
            timestamp=timestamp,
            location=location,
            risk_level=risk_level,
            risk_score=total_risk,
            contributing_factors=[f"temporal: {hour_risk}", f"spatial: {spatial_risk}"],
            recommendations=recommendations
        )
    
    def _calculate_distance(self, loc1: Tuple[float, float], loc2: Tuple[float, float]) -> float:
        """Calculate distance in meters"""
        lat_diff = (loc1[0] - loc2[0]) * 111000
        lon_diff = (loc1[1] - loc2[1]) * 111000
        return np.sqrt(lat_diff**2 + lon_diff**2)


class ThreatIntelligenceManager:
    """Main threat intelligence manager"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.threat_db = ThreatDatabase(config.get('database_path', 'threat_intelligence.db'))
        self.pattern_analyzer = PatternAnalyzer(self.threat_db)
        self.risk_predictor = RiskPredictor(self.threat_db, self.pattern_analyzer)
        self.last_pattern_update = datetime.now() - timedelta(hours=6)
        
        logging.info("ThreatIntelligenceManager initialized")
    
    def process_detection(self, detection: FusedDetection) -> ThreatIntelligence:
        """Process fused detection into threat intelligence"""
        threat = ThreatIntelligence(
            threat_id=f"threat_{detection.detection_id}",
            timestamp=detection.timestamp,
            threat_type=self._classify_threat_type(detection),
            location=detection.location,
            confidence=detection.confidence,
            severity=detection.threat_level,
            source='detection',
            evidence={
                'detection_id': detection.detection_id,
                'sensors': detection.contributing_sensors,
                'method': detection.fusion_method
            }
        )
        
        self.threat_db.store_threat(threat)
        
        # Update patterns periodically
        if datetime.now() - self.last_pattern_update >= timedelta(hours=6):
            self.pattern_analyzer.update_patterns()
            self.last_pattern_update = datetime.now()
        
        return threat
    
    def _classify_threat_type(self, detection: FusedDetection) -> str:
        """Classify threat type from detection"""
        if 'sonar' in detection.contributing_sensors:
            return 'submarine' if detection.location[2] < -50 else 'vessel'
        return 'unknown'
    
    def get_current_risk_assessment(self, location: Tuple[float, float, float]) -> RiskAssessment:
        """Get current risk assessment"""
        return self.risk_predictor.assess_risk(location)
    
    def get_threat_summary(self, hours_back: int = 24) -> Dict[str, Any]:
        """Get threat summary"""
        start_time = datetime.now() - timedelta(hours=hours_back)
        threats = self.threat_db.query_threats(start_time=start_time)
        
        summary = {
            'total_threats': len(threats),
            'by_severity': defaultdict(int),
            'recent_patterns': len(self.pattern_analyzer.patterns)
        }
        
        for threat in threats:
            summary['by_severity'][threat.severity] += 1
        
        return dict(summary)
    
    def predict_threats(self, location: Tuple[float, float, float], 
                       hours_ahead: int = 24) -> List[Dict[str, Any]]:
        """Predict potential threats"""
        predictions = []
        current_risk = self.risk_predictor.assess_risk(location)
        
        for pattern in self.pattern_analyzer.patterns:
            if pattern.pattern_type == 'spatial_cluster':
                for pattern_loc in pattern.locations:
                    distance = self.risk_predictor._calculate_distance(location[:2], pattern_loc[:2])
                    if distance < 3000:
                        predictions.append({
                            'type': 'spatial_pattern',
                            'confidence': pattern.confidence * 0.6,
                            'description': f"Near hotspot: {pattern.description}"
                        })
        
        return predictions


def create_threat_intelligence_manager(config: Dict[str, Any]) -> ThreatIntelligenceManager:
    """Create threat intelligence manager"""
    return ThreatIntelligenceManager(config)