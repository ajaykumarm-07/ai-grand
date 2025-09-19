# CNS Complete Production App

## Overview

The CNS Complete Production App is a unified FastAPI application that integrates all components of the Enhanced Continuous Notification System into a single, production-ready service. This comprehensive solution combines notification endpoints, administrative functionality, role-based access control, and database-driven operations with full audit logging.

## 🚀 **Key Features**

### ✅ **Unified Architecture**
- **Single Application**: All functionality in one cohesive FastAPI app
- **Database-Driven**: Templates and recipients managed in PostgreSQL
- **Role-Based Access**: Admin, Editor, and Viewer roles with specific permissions
- **Audit Logging**: Comprehensive event tracking and compliance
- **Production Ready**: Environment-based configuration and security

### ✅ **Notification System**
- **Multi-Channel Delivery**: Webhook, Email (SMTP), SMS (Twilio)
- **Maritime-Specific Alerts**: Support for underwater threat detection
- **Template System**: Jinja2-based rendering with channel-specific templates
- **Database-Driven Recipients**: Smart filtering by severity and threat type
- **Explainable AI Integration**: Support for Grad-CAM and SHAP explanations

### ✅ **Security & Authentication**
- **API Key Authentication**: SHA-256 hashed keys with environment pepper
- **Role-Based Permissions**: Fine-grained access control
- **SQL Injection Protection**: SQLAlchemy ORM exclusively
- **Audit Trail**: Complete event logging with timestamps
- **Environment Configuration**: All secrets in environment variables

## 🏗️ **Architecture**

### **Database Schema**
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   api_keys      │    │    alerts       │    │   deliveries    │
├─────────────────┤    ├─────────────────┤    ├─────────────────┤
│ id              │    │ id              │    │ id              │
│ name            │    │ alert_id (UK)   │    │ alert_id (FK)   │
│ hashed_key (UK) │    │ source          │    │ channel         │
│ role            │    │ metric          │    │ recipient       │
│ active          │    │ severity        │    │ success         │
│ created_at      │    │ threat_type     │    │ delivered_at    │
│ last_used_at    │    │ confidence      │    └─────────────────┘
│ created_by      │    │ location (JSON) │
│ description     │    │ xai_explanation │
└─────────────────┘    │ created_at      │
                       └─────────────────┘

┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   templates     │    │   recipients    │    │   audit_log     │
├─────────────────┤    ├─────────────────┤    ├─────────────────┤
│ id              │    │ id              │    │ id              │
│ name (UK)       │    │ name            │    │ event_type      │
│ channel         │    │ channel         │    │ api_key_name    │
│ template_content│    │ address         │    │ resource_type   │
│ is_active       │    │ severity_filter │    │ resource_id     │
│ created_at      │    │ threat_filter   │    │ details (JSON)  │
│ updated_at      │    │ is_active       │    │ created_at      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### **Role Permissions**
```python
ADMIN   = {"read", "write", "delete", "manage_users", "manage_api_keys"}
EDITOR  = {"read", "write"}
VIEWER  = {"read"}
```

## 🚀 **Quick Start**

### **1. Using Docker Compose (Recommended)**
```bash
# Clone and navigate to project
cd "AI GRAND PS2"

# Configure environment
cp .env.example .env
# Edit .env with your settings

# Start all services
docker-compose up --build

# Services available:
# - Complete App: http://localhost:8000
# - PostgreSQL: localhost:5432
# - Redis: localhost:6379
# - MailHog UI: http://localhost:8025
```

### **2. Manual Setup**
```bash
# Install dependencies
pip install fastapi uvicorn sqlalchemy[asyncio] asyncpg aiosmtplib httpx python-dotenv jinja2 pydantic
pip install twilio  # Optional for SMS

# Set environment variables
export DATABASE_URL="postgresql+asyncpg://cns:cns_pass@localhost:5432/cns"
export APP_KEY_PEPPER="your-super-secret-random-pepper-string"
export ALERT_SMTP_USER="your_smtp_user"
export ALERT_SMTP_PASS="your_smtp_password"

# Run database migrations
alembic upgrade head

# Start the application
uvicorn cns_complete_app:app --reload --port 8000

# Check logs for bootstrap admin key:
# 🔑 Default admin API key created: cns_ABC123...
```

## 📖 **API Documentation**

### **Authentication**
All protected endpoints require the `X-API-Key` header:
```bash
curl -H "X-API-Key: cns_your_api_key_here" http://localhost:8000/config
```

### **Public Endpoints**
```bash
# Health check
GET /health

# Service configuration (requires auth)
GET /config
```

### **Notification Endpoints (Editor/Admin)**
```bash
# Send generic alert
POST /alert
{
  "source": "sensor-01",
  "metric": "cpu_usage",
  "value": 95,
  "channels": ["webhook", "email"]
}

# Send maritime alert
POST /alert/maritime
{
  "source": "sonar-array-01",
  "metric": "underwater_explosion", 
  "value": 1,
  "threat_type": "underwater_explosion",
  "confidence": 0.85,
  "location": {"lat": 42.3601, "lon": -71.0589, "depth": 15.0},
  "channels": ["webhook", "email", "sms"]
}

# Test maritime alert
POST /test/maritime-alert
```

### **API Key Management (Admin Only)**
```bash
# Create API key
POST /admin/api-keys
{
  "name": "security-team",
  "role": "editor",
  "description": "API key for security operations"
}

# List API keys
GET /admin/api-keys

# Revoke API key
DELETE /admin/api-keys/{key_id}
```

### **Template Management (Editor/Admin)**
```bash
# Create template
POST /admin/templates
{
  "name": "maritime-email",
  "channel": "email",
  "template_content": "<h2>Maritime Alert</h2><p>Threat: {{threat_type}}</p>",
  "description": "Maritime security email template"
}

# List templates
GET /admin/templates?channel=email

# Update template
PUT /admin/templates/{template_id}
{
  "template_content": "<h2>Updated Template</h2>",
  "is_active": true
}

# Delete template
DELETE /admin/templates/{template_id}
```

### **Recipient Management (Editor/Admin)**
```bash
# Create recipient
POST /admin/recipients
{
  "name": "Security Team",
  "channel": "email",
  "address": "security@maritime.com",
  "severity_filter": ["critical", "high"],
  "threat_type_filter": ["underwater_explosion", "submarine"]
}

# List recipients
GET /admin/recipients?channel=email&is_active=true

# Update recipient
PUT /admin/recipients/{recipient_id}
{
  "severity_filter": ["critical"],
  "is_active": true
}

# Delete recipient
DELETE /admin/recipients/{recipient_id}
```

### **System Monitoring (Admin Only)**
```bash
# System statistics
GET /admin/system/stats

# Audit log
GET /admin/audit-log?limit=50&event_type=alert_sent
```

## 🔧 **Configuration**

### **Environment Variables**
```bash
# Core Configuration
DATABASE_URL=postgresql+asyncpg://cns:cns_pass@localhost:5432/cns
APP_KEY_PEPPER=your-super-secret-random-pepper-string
API_KEY_HEADER_NAME=X-API-Key

# SMTP Configuration (Project Specification)
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
ALERT_SMTP_USER=your_smtp_username
ALERT_SMTP_PASS=your_smtp_password
FROM_EMAIL=alerts@maritime-security.com

# Twilio Configuration (Project Specification)
TWILIO_SID=your_twilio_account_sid
TWILIO_TOKEN=your_twilio_auth_token
TWILIO_FROM=+1234567890

# Rate Limiting
DEFAULT_SUPPRESSION_WINDOW=60
DEFAULT_MAX_PER_WINDOW=5

# Admin Setup
DEFAULT_ADMIN_KEY_NAME=bootstrap-admin
```

### **Database Migrations**
```bash
# Apply all migrations
alembic upgrade head

# Create new migration
alembic revision --autogenerate -m "Add new feature"

# Check current version
alembic current

# View migration history
alembic history
```

## 🔐 **Security Features**

### **API Key Security**
- **SHA-256 Hashing**: Keys hashed with environment pepper
- **One-Time Display**: Keys shown only at creation
- **Last Used Tracking**: Automatic timestamp updates
- **Self-Protection**: Users cannot revoke own keys

### **SQL Injection Protection**
- **SQLAlchemy ORM**: All database queries use ORM
- **Parameterized Queries**: No raw SQL execution
- **Input Validation**: Pydantic model validation

### **Audit Logging**
```python
# All events logged:
EventType.API_KEY_CREATED
EventType.API_KEY_REVOKED  
EventType.API_KEY_USED
EventType.ALERT_SENT
EventType.DELIVERY_SUCCESS
EventType.DELIVERY_FAILED
EventType.TEMPLATE_CREATED
EventType.RECIPIENT_CREATED
```

## 🌊 **Maritime Security Integration**

### **Threat Types Supported**
- `underwater_explosion` (Critical priority)
- `drone` (High priority) 
- `submarine` (Critical priority)
- `torpedo` (Critical priority)
- `uuv` (Medium priority)
- `diver` (Medium priority)
- `mine` (Medium priority)
- `vessel` (Low priority)

### **Binary Anomaly Detection**
Following project specifications for binary classification:
- **Anomalies**: underwater_explosion, drone
- **Normal**: ambient_noise, ship_engine, ocean_current

### **Explainable AI Support**
```json
{
  "xai_explanation": {
    "grad_cam": "melspectrogram_heatmap_64x128",
    "shap": "feature_attribution_50_samples"
  }
}
```

### **Maritime Alert Example**
```bash
curl -X POST http://localhost:8000/alert/maritime \
  -H "Content-Type: application/json" \
  -H "X-API-Key: cns_ABC123..." \
  -d '{
    "source": "sonar-array-01",
    "metric": "underwater_explosion",
    "value": 1,
    "threat_type": "underwater_explosion",
    "confidence": 0.92,
    "location": {"lat": 42.3601, "lon": -71.0589, "depth": 15.0},
    "sensor_ids": ["hydro_001", "sonar_001", "passive_001"],
    "environment": {
      "water_depth": 45,
      "border_proximity": 15,
      "vessel_density": 3
    },
    "fusion_data": {
      "sensor_agreement": 3,
      "fusion_confidence": 0.88,
      "time_window": 10
    },
    "xai_explanation": {
      "grad_cam": "high_frequency_activation_pattern",
      "shap": "acoustic_signature_features"
    },
    "channels": ["webhook", "email", "sms"]
  }'
```

## 📊 **Monitoring & Analytics**

### **System Statistics**
```bash
curl -H "X-API-Key: cns_admin_key" http://localhost:8000/admin/system/stats
```

**Response:**
```json
{
  "resources": {
    "alerts": 1247,
    "deliveries": 3741,
    "templates": 12,
    "recipients": 8,
    "api_keys": 5
  },
  "delivery_success_rate": 98.7,
  "maritime_features": {
    "threat_types_supported": ["underwater_explosion", "drone", "submarine"],
    "explainable_ai": true,
    "multi_sensor_fusion": true,
    "binary_anomaly_detection": true
  }
}
```

### **Audit Trail**
```bash
curl -H "X-API-Key: cns_admin_key" "http://localhost:8000/admin/audit-log?limit=10"
```

### **Health Monitoring**
```bash
# Application health
curl http://localhost:8000/health

# Database health (requires auth)
curl -H "X-API-Key: cns_admin_key" http://localhost:8000/admin/system/stats
```

## 🚀 **Production Deployment**

### **Docker Compose Production**
```yaml
# docker-compose.prod.yml
version: '3.8'
services:
  app:
    image: cns-complete:latest
    environment:
      - DATABASE_URL=postgresql+asyncpg://user:pass@prod-db:5432/cns
      - APP_KEY_PEPPER=${APP_KEY_PEPPER}
      - ALERT_SMTP_USER=${SMTP_USER}
      - ALERT_SMTP_PASS=${SMTP_PASS}
    deploy:
      replicas: 3
      resources:
        limits:
          memory: 512M
        reservations:
          memory: 256M
```

### **Environment Security**
```bash
# Generate secure pepper
export APP_KEY_PEPPER="$(openssl rand -base64 32)"

# Use secure database credentials
export DATABASE_URL="postgresql+asyncpg://secure_user:strong_password@prod-db:5432/cns"

# Configure production SMTP
export ALERT_SMTP_USER="prod-alerts@company.com"
export ALERT_SMTP_PASS="secure-app-password"
```

### **Kubernetes Deployment**
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: cns-complete-app
spec:
  replicas: 3
  selector:
    matchLabels:
      app: cns-complete-app
  template:
    metadata:
      labels:
        app: cns-complete-app
    spec:
      containers:
      - name: cns-app
        image: cns-complete:latest
        ports:
        - containerPort: 8000
        env:
        - name: DATABASE_URL
          valueFrom:
            secretKeyRef:
              name: cns-secrets
              key: database-url
        - name: APP_KEY_PEPPER
          valueFrom:
            secretKeyRef:
              name: cns-secrets
              key: app-key-pepper
```

## 🧪 **Testing**

### **Basic API Test**
```bash
#!/bin/bash
# Test the complete app

BASE_URL="http://localhost:8000"
ADMIN_KEY="your-bootstrap-admin-key"

echo "Testing CNS Complete App..."

# Test health
curl -s "$BASE_URL/health" | jq .

# Test authenticated config
curl -s -H "X-API-Key: $ADMIN_KEY" "$BASE_URL/config" | jq .

# Create test template
curl -s -X POST "$BASE_URL/admin/templates" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $ADMIN_KEY" \
  -d '{
    "name": "test-email",
    "channel": "email",
    "template_content": "<h2>Test Alert</h2><p>{{threat_type}}: {{severity}}</p>"
  }' | jq .

# Create test recipient
curl -s -X POST "$BASE_URL/admin/recipients" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $ADMIN_KEY" \
  -d '{
    "name": "Test Recipient",
    "channel": "email",
    "address": "test@example.com",
    "severity_filter": ["critical", "high"]
  }' | jq .

# Send test maritime alert
curl -s -X POST "$BASE_URL/test/maritime-alert" \
  -H "X-API-Key: $ADMIN_KEY" | jq .

echo "Tests completed!"
```

## 🔧 **Troubleshooting**

### **Common Issues**

1. **Bootstrap Admin Key Not Showing**
   - Check application logs: `docker-compose logs app`
   - Ensure `APP_KEY_PEPPER` is set
   - Restart service to regenerate

2. **Database Connection Failed**
   - Verify `DATABASE_URL` format
   - Check PostgreSQL is running
   - Run migrations: `alembic upgrade head`

3. **SMTP Delivery Failed**
   - Verify `ALERT_SMTP_USER` and `ALERT_SMTP_PASS`
   - Check SMTP host and port
   - Test with MailHog for development

4. **API Permission Denied**
   - Check API key is active
   - Verify role has required permissions
   - Check `X-API-Key` header format

### **Debug Commands**
```bash
# View application logs
docker-compose logs -f app

# Check database
docker-compose exec db psql -U cns -d cns -c "SELECT * FROM api_keys;"

# Test database migration
docker-compose exec app alembic current

# Check Redis
docker-compose exec redis redis-cli ping
```

## 📋 **TODO / Future Enhancements**

### **Short Term**
- [ ] Web UI for administrative functions
- [ ] Metrics collection (Prometheus integration)
- [ ] Rate limiting per API key
- [ ] Webhook signature verification

### **Long Term**
- [ ] Multi-tenant support
- [ ] Advanced analytics dashboard
- [ ] Machine learning threat scoring
- [ ] Integration with external threat intelligence feeds
- [ ] Mobile app for alert management

## 📄 **License & Support**

This is a production-ready prototype for the CNS Maritime Security Platform. For production deployment, ensure proper security review, monitoring setup, and backup procedures.

For support or questions, refer to the comprehensive documentation and API specifications included in this repository.