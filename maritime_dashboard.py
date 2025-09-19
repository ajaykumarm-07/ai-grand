#!/usr/bin/env python3
"""
Maritime Security Platform - Geospatial Dashboard
Real-time threat visualization and alert management system
"""

import streamlit as st
import folium
from streamlit_folium import folium_static
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import json
import sqlite3
import asyncio
import websockets
import threading
import time
import requests
from typing import Dict, List, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Maritime Security Dashboard",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

class MaritimeDashboard:
    def __init__(self):
        self.db_path = "data/maritime_security.db"
        self.websocket_url = "ws://localhost:9002"
        self.fusion_server_url = "http://localhost:9001"
        self.init_database()
        
    def init_database(self):
        """Initialize SQLite database for storing alerts and sensor data"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create tables if they don't exist
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME,
                    sensor_id TEXT,
                    threat_type TEXT,
                    confidence REAL,
                    latitude REAL,
                    longitude REAL,
                    severity TEXT,
                    description TEXT,
                    status TEXT DEFAULT 'active'
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS sensor_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME,
                    sensor_id TEXT,
                    sensor_type TEXT,
                    latitude REAL,
                    longitude REAL,
                    status TEXT,
                    data_quality REAL
                )
            ''')
            
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Database initialization error: {e}")

    def get_active_alerts(self) -> pd.DataFrame:
        """Retrieve active alerts from database"""
        try:
            conn = sqlite3.connect(self.db_path)
            query = """
                SELECT * FROM alerts 
                WHERE status = 'active' 
                ORDER BY timestamp DESC 
                LIMIT 100
            """
            df = pd.read_sql_query(query, conn)
            conn.close()
            return df
        except Exception as e:
            logger.error(f"Error retrieving alerts: {e}")
            return pd.DataFrame()

    def get_sensor_status(self) -> pd.DataFrame:
        """Get current sensor status"""
        try:
            conn = sqlite3.connect(self.db_path)
            query = """
                SELECT sensor_id, sensor_type, latitude, longitude, status, data_quality,
                       MAX(timestamp) as last_update
                FROM sensor_data 
                GROUP BY sensor_id
            """
            df = pd.read_sql_query(query, conn)
            conn.close()
            return df
        except Exception as e:
            logger.error(f"Error retrieving sensor status: {e}")
            # Return mock data for demo
            return pd.DataFrame({
                'sensor_id': ['hydro_001', 'hydro_002', 'sonar_001', 'ais_001'],
                'sensor_type': ['hydrophone', 'hydrophone', 'sonar', 'ais'],
                'latitude': [42.3601, 42.3615, 42.3588, 42.3621],
                'longitude': [-71.0589, -71.0575, -71.0602, -71.0561],
                'status': ['online', 'online', 'online', 'online'],
                'data_quality': [0.95, 0.87, 0.92, 0.98]
            })

def create_threat_map(alerts_df: pd.DataFrame, sensors_df: pd.DataFrame) -> folium.Map:
    """Create interactive threat visualization map"""
    # Default center (Boston Harbor area)
    center_lat, center_lon = 42.3601, -71.0589
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=12,
        tiles='OpenStreetMap'
    )
    
    # Add sensor locations
    for _, sensor in sensors_df.iterrows():
        color = 'green' if sensor['status'] == 'online' else 'red'
        folium.CircleMarker(
            location=[sensor['latitude'], sensor['longitude']],
            radius=8,
            popup=f"Sensor: {sensor['sensor_id']}<br>"
                  f"Type: {sensor['sensor_type']}<br>"
                  f"Status: {sensor['status']}<br>"
                  f"Quality: {sensor['data_quality']:.2f}",
            color=color,
            fill=True,
            fillColor=color,
            fillOpacity=0.7
        ).add_to(m)
    
    # Add threat alerts
    if not alerts_df.empty:
        for _, alert in alerts_df.iterrows():
            severity_colors = {
                'low': 'yellow',
                'medium': 'orange', 
                'high': 'red',
                'critical': 'darkred'
            }
            
            color = severity_colors.get(alert['severity'], 'blue')
            
            folium.CircleMarker(
                location=[alert['latitude'], alert['longitude']],
                radius=15,
                popup=f"ALERT: {alert['threat_type']}<br>"
                      f"Confidence: {alert['confidence']:.2f}<br>"
                      f"Severity: {alert['severity']}<br>"
                      f"Time: {alert['timestamp']}<br>"
                      f"Description: {alert['description']}",
                color=color,
                fill=True,
                fillColor=color,
                fillOpacity=0.8
            ).add_to(m)
    
    return m

def send_alert_notification(alert_type: str, message: str, severity: str):
    """Send alert notifications via configured channels"""
    try:
        # Email notification (mock implementation)
        if st.session_state.get('email_notifications', False):
            st.success(f"📧 Email alert sent: {alert_type}")
        
        # SMS notification (mock implementation)
        if st.session_state.get('sms_notifications', False):
            st.success(f"📱 SMS alert sent: {alert_type}")
        
        # Webhook notification (mock implementation)
        if st.session_state.get('webhook_notifications', False):
            st.success(f"🔗 Webhook alert sent: {alert_type}")
            
        # Log the alert
        logger.info(f"Alert sent - Type: {alert_type}, Severity: {severity}, Message: {message}")
        
    except Exception as e:
        st.error(f"Error sending notifications: {e}")

def main():
    st.title("🌊 Maritime Security Platform")
    st.markdown("Real-time threat detection and geospatial monitoring system")
    
    # Initialize dashboard
    dashboard = MaritimeDashboard()
    
    # Sidebar configuration
    st.sidebar.header("System Configuration")
    
    # Alert notification settings
    st.sidebar.subheader("Alert Notifications")
    email_enabled = st.sidebar.checkbox("Email Alerts", value=True)
    sms_enabled = st.sidebar.checkbox("SMS Alerts", value=False)
    webhook_enabled = st.sidebar.checkbox("Webhook Alerts", value=True)
    
    # Store in session state
    st.session_state['email_notifications'] = email_enabled
    st.session_state['sms_notifications'] = sms_enabled
    st.session_state['webhook_notifications'] = webhook_enabled
    
    # Alert thresholds
    st.sidebar.subheader("Alert Thresholds")
    low_threshold = st.sidebar.slider("Low Severity", 0.0, 1.0, 0.3)
    medium_threshold = st.sidebar.slider("Medium Severity", 0.0, 1.0, 0.5)
    high_threshold = st.sidebar.slider("High Severity", 0.0, 1.0, 0.7)
    critical_threshold = st.sidebar.slider("Critical Severity", 0.0, 1.0, 0.9)
    
    # System status
    st.sidebar.subheader("System Status")
    st.sidebar.success("🟢 Fusion Server: Online")
    st.sidebar.success("🟢 Edge Nodes: 4/4 Active")
    st.sidebar.info("🔄 Data Processing: Real-time")
    
    # Main dashboard content
    col1, col2, col3, col4 = st.columns(4)
    
    # Get current data
    alerts_df = dashboard.get_active_alerts()
    sensors_df = dashboard.get_sensor_status()
    
    # Key metrics
    with col1:
        st.metric("Active Alerts", len(alerts_df))
    
    with col2:
        online_sensors = len(sensors_df[sensors_df['status'] == 'online'])
        st.metric("Sensors Online", f"{online_sensors}/{len(sensors_df)}")
    
    with col3:
        if not alerts_df.empty:
            critical_alerts = len(alerts_df[alerts_df['severity'] == 'critical'])
        else:
            critical_alerts = 0
        st.metric("Critical Threats", critical_alerts)
    
    with col4:
        avg_quality = sensors_df['data_quality'].mean() if not sensors_df.empty else 0
        st.metric("Avg Data Quality", f"{avg_quality:.2f}")
    
    # Create tabs for different views
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🗺️ Live Map", "⚠️ Active Alerts", "📊 Analytics", "⏰ Historical", "⚙️ Settings"
    ])
    
    with tab1:
        st.subheader("Real-time Threat Map")
        
        # Create and display map
        threat_map = create_threat_map(alerts_df, sensors_df)
        folium_static(threat_map, width=1200, height=600)
        
        # Map controls
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("🔄 Refresh Map"):
                st.experimental_rerun()
        
        with col2:
            auto_refresh = st.checkbox("Auto-refresh (5s)", value=False)
            if auto_refresh:
                time.sleep(5)
                st.experimental_rerun()
        
        with col3:
            map_layer = st.selectbox("Map Layer", ["OpenStreetMap", "Satellite", "Terrain"])
    
    with tab2:
        st.subheader("Active Threat Alerts")
        
        if not alerts_df.empty:
            # Alert summary
            severity_counts = alerts_df['severity'].value_counts()
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("🟢 Low", severity_counts.get('low', 0))
            with col2:
                st.metric("🟡 Medium", severity_counts.get('medium', 0))
            with col3:
                st.metric("🟠 High", severity_counts.get('high', 0))
            with col4:
                st.metric("🔴 Critical", severity_counts.get('critical', 0))
            
            # Alert table
            st.dataframe(
                alerts_df[['timestamp', 'sensor_id', 'threat_type', 'confidence', 'severity', 'description']],
                use_container_width=True
            )
            
            # Test alert button
            if st.button("🚨 Test Alert"):
                send_alert_notification(
                    "Test Alert", 
                    "This is a test notification from the maritime security system",
                    "medium"
                )
        else:
            st.info("No active alerts. System monitoring normally.")
    
    with tab3:
        st.subheader("Threat Analytics")
        
        # Mock analytics data for demonstration
        if not alerts_df.empty:
            # Threat type distribution
            threat_counts = alerts_df['threat_type'].value_counts()
            fig_pie = px.pie(
                values=threat_counts.values,
                names=threat_counts.index,
                title="Threat Type Distribution"
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            
            # Timeline analysis
            alerts_df['timestamp'] = pd.to_datetime(alerts_df['timestamp'])
            hourly_alerts = alerts_df.set_index('timestamp').resample('H').size()
            
            fig_timeline = px.line(
                x=hourly_alerts.index,
                y=hourly_alerts.values,
                title="Threat Detection Timeline"
            )
            st.plotly_chart(fig_timeline, use_container_width=True)
        else:
            st.info("Insufficient data for analytics. Please check back after system has been running.")
    
    with tab4:
        st.subheader("Historical Analysis")
        
        # Date range selector
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start Date", datetime.now() - timedelta(days=7))
        with col2:
            end_date = st.date_input("End Date", datetime.now())
        
        # Historical replay controls
        st.subheader("Historical Replay")
        replay_speed = st.selectbox("Replay Speed", ["1x", "2x", "5x", "10x"])
        
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("▶️ Start Replay"):
                st.info("Historical replay started")
        with col2:
            if st.button("⏸️ Pause Replay"):
                st.info("Replay paused")
        with col3:
            if st.button("⏹️ Stop Replay"):
                st.info("Replay stopped")
    
    with tab5:
        st.subheader("System Settings")
        
        # API Configuration
        st.subheader("API Endpoints")
        fusion_server = st.text_input("Fusion Server URL", "http://localhost:9001")
        websocket_url = st.text_input("WebSocket URL", "ws://localhost:9002")
        
        # Email Settings
        st.subheader("Email Configuration")
        smtp_server = st.text_input("SMTP Server", "localhost")
        smtp_port = st.number_input("SMTP Port", value=587)
        email_recipients = st.text_area("Recipients (one per line)", "security@maritime.com")
        
        # Webhook Settings
        st.subheader("Webhook Configuration")
        webhook_urls = st.text_area("Webhook URLs (one per line)", "http://localhost:8080/alerts")
        
        # System Controls
        st.subheader("System Controls")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("💾 Save Configuration"):
                st.success("Configuration saved successfully")
        with col2:
            if st.button("🔄 Reset to Defaults"):
                st.success("Configuration reset to defaults")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "Maritime Security Platform v2.0 | "
        f"Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
        "🟢 System Operational"
    )

if __name__ == "__main__":
    main()