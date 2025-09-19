#!/usr/bin/env python3
"""
UDA Prototype Test Script
Demonstrates the complete functionality of the Underwater Domain Awareness prototype
"""

import asyncio
import httpx
import json
import time
import random
from datetime import datetime, timedelta

# Test configuration
API_BASE = "http://localhost:9000"
TEST_DURATION = 60  # seconds

# Sample sensor locations (North Atlantic)
SENSOR_LOCATIONS = [
    {"lat": 40.7128, "lon": -74.0060, "name": "NYC_Harbor"},
    {"lat": 51.5074, "lon": -0.1278, "name": "Thames_Estuary"},
    {"lat": 49.2827, "lon": -123.1207, "name": "Vancouver_Harbor"},
    {"lat": 37.7749, "lon": -122.4194, "name": "SF_Bay"},
    {"lat": 25.7617, "lon": -80.1918, "name": "Miami_Port"}
]

# Threat scenarios
THREAT_SCENARIOS = [
    {
        "type": "underwater_explosion",
        "probability": 0.1,
        "base_anomaly": 0.8,
        "description": "Underwater explosion detected"
    },
    {
        "type": "drone",
        "probability": 0.15,
        "base_anomaly": 0.7,
        "description": "Drone activity detected"
    },
    {
        "type": "submarine",
        "probability": 0.05,
        "base_anomaly": 0.9,
        "description": "Submarine contact"
    },
    {
        "type": "vessel_anomaly",
        "probability": 0.2,
        "base_anomaly": 0.6,
        "description": "Unusual vessel behavior"
    }
]


class UDATestClient:
    """Test client for UDA prototype"""
    
    def __init__(self, base_url: str = API_BASE):
        self.base_url = base_url
        self.session = None
        
    async def __aenter__(self):
        self.session = httpx.AsyncClient(base_url=self.base_url, timeout=30.0)
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.aclose()
    
    async def health_check(self):
        """Check API health"""
        try:
            response = await self.session.get("/api/v1/health")
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"❌ Health check failed: {e}")
            return None
    
    async def send_sensor_data(self, sensor_type: str, data: dict):
        """Send sensor data to API"""
        try:
            response = await self.session.post(f"/api/v1/sensors/{sensor_type}", json=data)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"❌ Failed to send {sensor_type} data: {e}")
            return None
    
    async def get_contacts(self, hours: int = 1):
        """Get recent contacts"""
        try:
            response = await self.session.get(f"/api/v1/contacts?hours={hours}")
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"❌ Failed to get contacts: {e}")
            return []
    
    async def get_alerts(self, hours: int = 1):
        """Get recent alerts"""
        try:
            response = await self.session.get(f"/api/v1/alerts?hours={hours}")
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"❌ Failed to get alerts: {e}")
            return []
    
    async def get_predictions(self):
        """Get threat predictions"""
        try:
            response = await self.session.get("/api/v1/predictions")
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"❌ Failed to get predictions: {e}")
            return []


def generate_hydrophone_data(location: dict, scenario: dict = None):
    """Generate realistic hydrophone sensor data"""
    base_data = {
        "sensor_type": "hydrophone",
        "sensor_id": f"HYDRO_{location['name']}_001",
        "latitude": location["lat"] + random.uniform(-0.01, 0.01),
        "longitude": location["lon"] + random.uniform(-0.01, 0.01),
        "confidence": random.uniform(0.7, 0.95),
        "raw_data": {
            "frequency_range": "20-2000Hz",
            "sample_rate": 44100,
            "duration": random.uniform(1.0, 5.0),
            "peak_frequency": random.uniform(100, 1000),
            "ambient_noise": random.uniform(-60, -40)  # dB
        }
    }
    
    if scenario and random.random() < scenario["probability"]:
        # Generate threat scenario
        base_data.update({
            "anomaly_score": scenario["base_anomaly"] + random.uniform(-0.1, 0.1),
            "threat_type": scenario["type"],
            "raw_data": {
                **base_data["raw_data"],
                "anomaly_signature": scenario["description"],
                "threat_confidence": random.uniform(0.6, 0.9)
            }
        })
    else:
        # Normal background data
        base_data.update({
            "anomaly_score": random.uniform(0.1, 0.4),
            "threat_type": None
        })
    
    return base_data


def generate_sonar_data(location: dict, scenario: dict = None):
    """Generate realistic sonar sensor data"""
    base_data = {
        "sensor_type": "sonar",
        "sensor_id": f"SONAR_{location['name']}_001",
        "latitude": location["lat"] + random.uniform(-0.01, 0.01),
        "longitude": location["lon"] + random.uniform(-0.01, 0.01),
        "confidence": random.uniform(0.8, 0.95),
        "raw_data": {
            "beam_angle": random.uniform(30, 120),
            "range_km": random.uniform(5, 50),
            "return_strength": random.uniform(-40, -10),  # dB
            "doppler_shift": random.uniform(-50, 50)  # Hz
        }
    }
    
    if scenario and random.random() < scenario["probability"]:
        # Generate threat scenario
        base_data.update({
            "anomaly_score": scenario["base_anomaly"] + random.uniform(-0.1, 0.1),
            "threat_type": scenario["type"],
            "raw_data": {
                **base_data["raw_data"],
                "target_classification": scenario["type"],
                "threat_confidence": random.uniform(0.7, 0.95)
            }
        })
    else:
        # Normal background data
        base_data.update({
            "anomaly_score": random.uniform(0.1, 0.3),
            "threat_type": None
        })
    
    return base_data


def generate_ais_data(location: dict, scenario: dict = None):
    """Generate realistic AIS sensor data"""
    base_data = {
        "sensor_type": "ais",
        "sensor_id": f"AIS_{location['name']}_001",
        "latitude": location["lat"] + random.uniform(-0.05, 0.05),
        "longitude": location["lon"] + random.uniform(-0.05, 0.05),
        "confidence": random.uniform(0.9, 0.99),
        "raw_data": {
            "mmsi": random.randint(200000000, 999999999),
            "vessel_name": f"VESSEL_{random.randint(1000, 9999)}",
            "vessel_type": random.choice(["Cargo", "Tanker", "Fishing", "Passenger"]),
            "speed_knots": random.uniform(0, 25),
            "course": random.uniform(0, 360),
            "navigation_status": random.choice(["Under way", "At anchor", "Moored"])
        }
    }
    
    if scenario and random.random() < scenario["probability"]:
        # Generate suspicious vessel behavior
        base_data.update({
            "anomaly_score": scenario["base_anomaly"] + random.uniform(-0.2, 0.1),
            "threat_type": scenario["type"],
            "raw_data": {
                **base_data["raw_data"],
                "anomaly_type": "erratic_movement",
                "speed_anomaly": True,
                "course_changes": random.randint(5, 15)
            }
        })
    else:
        # Normal vessel traffic
        base_data.update({
            "anomaly_score": random.uniform(0.05, 0.25),
            "threat_type": None
        })
    
    return base_data


async def run_sensor_simulation(client: UDATestClient, duration_seconds: int):
    """Run sensor data simulation"""
    print(f\"🎯 Starting {duration_seconds}s sensor simulation...\")
    
    end_time = time.time() + duration_seconds
    sensor_count = 0
    
    while time.time() < end_time:
        # Generate data from multiple sensors
        tasks = []
        
        for location in SENSOR_LOCATIONS:
            # Select random threat scenario (or None for normal data)
            scenario = random.choice(THREAT_SCENARIOS + [None, None, None])  # 25% threat probability
            
            # Generate different sensor types
            sensor_generators = [
                (\"hydrophone\", generate_hydrophone_data),
                (\"sonar\", generate_sonar_data),
                (\"ais\", generate_ais_data)
            ]
            
            sensor_type, generator = random.choice(sensor_generators)
            sensor_data = generator(location, scenario)
            
            # Send data asynchronously
            task = client.send_sensor_data(sensor_type, sensor_data)
            tasks.append(task)
            
            sensor_count += 1
        
        # Send all sensor data in parallel
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Log successful submissions
        successful = sum(1 for r in results if r is not None and not isinstance(r, Exception))
        print(f\"📡 Sent {successful}/{len(tasks)} sensor readings (total: {sensor_count})\")
        
        # Wait before next batch
        await asyncio.sleep(random.uniform(2, 5))
    
    print(f\"✅ Simulation complete - sent {sensor_count} sensor readings\")
    return sensor_count


async def monitor_system_response(client: UDATestClient):
    \"\"\"Monitor system response during simulation\"\"\"
    print(\"📊 Starting system monitoring...\n\")
    
    while True:
        # Get recent contacts
        contacts = await client.get_contacts(hours=1)
        alerts = await client.get_alerts(hours=1)
        predictions = await client.get_predictions()
        
        # Display summary
        print(f\"\\r🔍 Contacts: {len(contacts)}, 🚨 Alerts: {len(alerts)}, 🧠 Predictions: {len(predictions)}\", end=\"\")
        
        await asyncio.sleep(10)


async def display_final_results(client: UDATestClient):
    \"\"\"Display final test results\"\"\"
    print(\"\n\n📋 Final Test Results:\")
    print(\"=\" * 50)
    
    # Get health status
    health = await client.health_check()
    if health:
        print(f\"✅ System Status: {health['status']}\")
        print(f\"📊 Database Records:\")
        for key, value in health['counts'].items():
            print(f\"   {key.capitalize()}: {value}\")
    
    # Get recent activity
    contacts = await client.get_contacts(hours=2)
    alerts = await client.get_alerts(hours=2)
    predictions = await client.get_predictions()
    
    print(f\"\n🎯 Recent Activity (last 2 hours):\")
    print(f\"   Fused Contacts: {len(contacts)}\")
    print(f\"   Generated Alerts: {len(alerts)}\")
    print(f\"   Threat Predictions: {len(predictions)}\")
    
    # Show threat breakdown
    if contacts:
        threat_types = {}
        high_threat_count = 0
        total_threat_score = 0
        
        for contact in contacts:
            threat_type = contact['threat_type'] or 'normal'
            threat_types[threat_type] = threat_types.get(threat_type, 0) + 1
            
            if contact['threat_score'] >= 0.6:
                high_threat_count += 1
            total_threat_score += contact['threat_score']
        
        avg_threat_score = total_threat_score / len(contacts)
        
        print(f\"\n🧠 Threat Analysis:\")
        print(f\"   Average Threat Score: {avg_threat_score:.3f}\")
        print(f\"   High Threat Contacts (≥0.6): {high_threat_count}\")
        print(f\"   Threat Type Breakdown:\")
        for threat_type, count in threat_types.items():
            print(f\"     {threat_type}: {count}\")
    
    # Show recent alerts
    if alerts:
        print(f\"\n🚨 Recent Alerts:\")
        for alert in alerts[:5]:  # Show last 5 alerts
            timestamp = alert['timestamp'].split('T')[1][:8]  # Extract time
            print(f\"   {timestamp} [{alert['severity'].upper()}] {alert['alert_type']}: {alert['message'][:60]}...\")
    
    # Show predictions
    if predictions:
        latest_prediction = predictions[0]
        print(f\"\n🔮 Latest Threat Prediction:\")
        print(f\"   Probability: {latest_prediction['threat_probability']:.1%}\")
        print(f\"   Threat Type: {latest_prediction['threat_type'] or 'General'}\")
        print(f\"   Model: {latest_prediction['model_version']}\")
    
    print(\"\n\" + \"=\" * 50)
    print(\"🎉 UDA Prototype Test Complete!\")
    print(\"\n💡 Next Steps:\")
    print(\"   1. Check the Streamlit dashboard: streamlit run uda_prototype.py -- --dashboard\")
    print(\"   2. Explore API docs: http://localhost:9000/docs\")
    print(\"   3. View database records via API endpoints\")
    print(\"   4. Test with your own sensor data\")


async def main():
    \"\"\"Main test execution\"\"\"
    print(\"🌊 UDA Prototype Test Suite\")
    print(\"=\" * 30)
    print(\"Testing comprehensive underwater domain awareness functionality\n\")
    
    async with UDATestClient() as client:
        # Health check
        print(\"🔍 Checking API health...\")
        health = await client.health_check()
        if not health:
            print(\"❌ API not available. Please start the server:\")
            print(\"   uvicorn uda_prototype:app --reload --port 9000\")
            return
        
        print(f\"✅ API healthy - {health['status']}\")
        print(f\"📊 Current database: {health['counts']}\n\")
        
        # Start monitoring task
        monitor_task = asyncio.create_task(monitor_system_response(client))
        
        try:
            # Run sensor simulation
            sensor_count = await run_sensor_simulation(client, TEST_DURATION)
            
            # Wait for processing
            print(\"\n⏳ Waiting for sensor fusion and alert processing...\")
            await asyncio.sleep(15)
            
        finally:
            # Stop monitoring
            monitor_task.cancel()
            try:
                await monitor_task
            except asyncio.CancelledError:
                pass
        
        # Display results
        await display_final_results(client)


if __name__ == \"__main__\":
    print(\"Starting UDA Prototype Test...\")
    print(\"Make sure the API server is running: uvicorn uda_prototype:app --reload --port 9000\n\")
    
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print(\"\n\n🛑 Test interrupted by user\")
    except Exception as e:
        print(f\"\n\n❌ Test failed: {e}\")
        print(\"\nTroubleshooting:\")
        print(\"1. Ensure the API server is running\")
        print(\"2. Check that all dependencies are installed\")
        print(\"3. Verify the database is accessible\")