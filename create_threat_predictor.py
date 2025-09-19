#!/usr/bin/env python3
"""
Threat Predictor Model Generator

Creates a machine learning model for predictive threat intelligence
based on historical patterns and environmental factors.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib
from datetime import datetime, timedelta
import json

def generate_synthetic_threat_data(n_samples=10000):
    """Generate synthetic threat data for training the predictive model"""
    
    print(f"🔮 Generating {n_samples} synthetic threat intelligence samples...")
    
    np.random.seed(42)  # For reproducibility
    
    features = []
    labels = []
    
    for i in range(n_samples):
        # Environmental factors
        time_of_day = np.random.uniform(0, 24)  # Hour of day
        day_of_week = np.random.randint(0, 7)   # Day of week
        month = np.random.randint(1, 13)        # Month
        weather_condition = np.random.choice([0, 1, 2, 3])  # Clear, Cloudy, Rainy, Stormy
        sea_state = np.random.uniform(0, 9)     # Sea state (0-9 scale)
        water_temperature = np.random.normal(15, 5)  # Celsius
        visibility_km = np.random.exponential(10)   # Visibility in km
        
        # Maritime traffic patterns
        vessel_density = np.random.poisson(5)   # Number of vessels in area
        commercial_traffic = np.random.uniform(0, 1)
        military_presence = np.random.uniform(0, 0.3)
        
        # Historical threat patterns
        recent_alerts = np.random.poisson(2)    # Recent alerts in area
        threat_history = np.random.uniform(0, 1)  # Historical threat level
        
        # Acoustic environment
        ambient_noise_level = np.random.normal(50, 10)  # dB
        frequency_activity = np.random.uniform(0, 1)    # Frequency domain activity
        
        # Geographic factors
        distance_to_port = np.random.exponential(20)    # km
        water_depth = np.random.exponential(100)        # meters
        border_proximity = np.random.exponential(50)    # km to international border
        
        # Create feature vector
        feature_vector = [
            time_of_day, day_of_week, month, weather_condition, sea_state,
            water_temperature, visibility_km, vessel_density, commercial_traffic,
            military_presence, recent_alerts, threat_history, ambient_noise_level,
            frequency_activity, distance_to_port, water_depth, border_proximity
        ]
        
        # Generate threat label based on realistic patterns
        threat_score = 0.0
        
        # Time-based factors
        if 22 <= time_of_day or time_of_day <= 6:  # Night operations
            threat_score += 0.3
        if day_of_week in [5, 6]:  # Weekend
            threat_score += 0.1
            
        # Environmental factors
        if weather_condition >= 2:  # Poor weather
            threat_score += 0.2
        if sea_state > 6:  # High sea state
            threat_score += 0.15
        if visibility_km < 5:  # Poor visibility
            threat_score += 0.25
            
        # Traffic patterns
        if vessel_density < 2:  # Low traffic (suspicious)
            threat_score += 0.2
        if military_presence > 0.1:
            threat_score += 0.3
            
        # Historical patterns
        threat_score += threat_history * 0.4
        threat_score += min(recent_alerts / 5, 0.3)
        
        # Geographic factors
        if distance_to_port > 50:  # Far from port
            threat_score += 0.15
        if border_proximity < 20:  # Near border
            threat_score += 0.25
            
        # Add some randomness
        threat_score += np.random.normal(0, 0.1)
        
        # Convert to binary classification
        is_threat = 1 if threat_score > 0.6 else 0
        
        features.append(feature_vector)
        labels.append(is_threat)
    
    feature_names = [
        'time_of_day', 'day_of_week', 'month', 'weather_condition', 'sea_state',
        'water_temperature', 'visibility_km', 'vessel_density', 'commercial_traffic',
        'military_presence', 'recent_alerts', 'threat_history', 'ambient_noise_level',
        'frequency_activity', 'distance_to_port', 'water_depth', 'border_proximity'
    ]
    
    df = pd.DataFrame(features, columns=feature_names)
    df['threat_label'] = labels
    
    print(f"   ✅ Generated data with {df['threat_label'].sum()} threat samples ({df['threat_label'].mean():.1%} threat rate)")
    
    return df, feature_names

def train_threat_predictor(df, feature_names):
    """Train the threat prediction model"""
    
    print("🤖 Training predictive threat intelligence model...")
    
    X = df[feature_names]
    y = df['threat_label']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight='balanced'
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    print("   📊 Model Performance:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Threat']))
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n   🔍 Top 5 Most Important Features:")
    for _, row in feature_importance.head().iterrows():
        print(f"      {row['feature']}: {row['importance']:.3f}")
    
    return model, scaler, feature_importance

def save_threat_predictor(model, scaler, feature_names, feature_importance):
    """Save the trained model and metadata"""
    
    print("💾 Saving threat predictor model...")
    
    # Save model and scaler
    model_data = {
        'model': model,
        'scaler': scaler,
        'feature_names': feature_names,
        'feature_importance': feature_importance.to_dict('records'),
        'training_timestamp': datetime.now().isoformat(),
        'model_version': '1.0.0'
    }
    
    joblib.dump(model_data, 'models/threat_predictor.joblib')
    
    # Save metadata as JSON for easy access
    metadata = {
        'feature_names': feature_names,
        'model_type': 'RandomForestClassifier',
        'training_timestamp': datetime.now().isoformat(),
        'model_version': '1.0.0',
        'performance_metrics': {
            'n_estimators': 100,
            'max_depth': 10,
            'training_samples': 8000,
            'test_samples': 2000
        },
        'feature_importance': feature_importance.head(10).to_dict('records')
    }
    
    with open('models/threat_predictor_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"   ✅ Model saved: models/threat_predictor.joblib")
    print(f"   ✅ Metadata saved: models/threat_predictor_metadata.json")

def test_threat_predictor():
    """Test the saved threat predictor model"""
    
    print("🧪 Testing saved threat predictor...")
    
    # Load model
    model_data = joblib.load('models/threat_predictor.joblib')
    model = model_data['model']
    scaler = model_data['scaler']
    feature_names = model_data['feature_names']
    
    # Create test scenarios
    test_scenarios = [
        {
            'name': 'Normal Daytime Operations',
            'features': [12, 2, 6, 0, 3, 18, 15, 5, 0.8, 0.05, 0, 0.1, 45, 0.3, 10, 50, 100]
        },
        {
            'name': 'Nighttime Suspicious Activity',
            'features': [2, 5, 8, 2, 6, 15, 3, 1, 0.1, 0.2, 3, 0.7, 55, 0.8, 80, 200, 15]
        },
        {
            'name': 'Border Area High Alert',
            'features': [18, 0, 3, 1, 4, 12, 8, 2, 0.3, 0.3, 5, 0.9, 60, 0.9, 120, 300, 5]
        }
    ]
    
    for scenario in test_scenarios:
        features = np.array(scenario['features']).reshape(1, -1)
        features_scaled = scaler.transform(features)
        
        threat_prob = model.predict_proba(features_scaled)[0, 1]
        is_threat = model.predict(features_scaled)[0]
        
        print(f"   📋 {scenario['name']}:")
        print(f"      Threat Probability: {threat_prob:.3f}")
        print(f"      Classification: {'🚨 THREAT' if is_threat else '✅ NORMAL'}")

def main():
    """Main execution function"""
    
    print("🔮 Maritime Security - Threat Predictor Model Generator")
    print("=" * 60)
    
    # Generate synthetic data
    df, feature_names = generate_synthetic_threat_data(10000)
    
    # Train model
    model, scaler, feature_importance = train_threat_predictor(df, feature_names)
    
    # Save model
    save_threat_predictor(model, scaler, feature_names, feature_importance)
    
    # Test model
    test_threat_predictor()
    
    print("\n✅ Threat predictor model generation complete!")
    print("   Ready for use in fusion_server.py")

if __name__ == "__main__":
    main()