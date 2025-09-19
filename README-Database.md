# Enhanced Continuous Notification System - Database Backend Setup Guide

## Overview

This guide covers the backend upgrade with async SQLAlchemy models, Alembic migrations, and admin endpoints for the Enhanced Continuous Notification System.

## Features Added

### ✅ **Database Backend**
- **Async SQLAlchemy 2.0** with asyncpg for PostgreSQL
- **Database Models**: Alert, Delivery, Template, Recipient
- **Alembic Migrations** for schema management
- **Admin API** with CRUD endpoints for templates and recipients

### ✅ **API Endpoints**
- **Admin Endpoints** (protected by API key):
  - Templates: CRUD operations for notification templates
  - Recipients: CRUD operations for notification recipients  
  - Alerts: View and manage alert history
  - Deliveries: Track delivery success/failure rates
  - Statistics: Alert and delivery analytics

## Quick Start

### 1. Install Dependencies
```bash
# Install database dependencies
pip install -r requirements-db.txt

# Or install manually
pip install sqlalchemy[asyncio] asyncpg alembic fastapi uvicorn pydantic
```

### 2. Environment Configuration
```bash
# Copy environment template
cp .env.example .env

# Configure database URL in .env
DATABASE_URL=postgresql+asyncpg://cns:cns_pass@localhost:5432/cns
ADMIN_API_KEY=your-secure-api-key
```

### 3. Database Setup

#### Option A: Docker Compose (Recommended)
```bash
# Start all services including PostgreSQL
docker-compose up --build

# Services will be available at:
# - Notification API: http://localhost:8000
# - Admin API: http://localhost:8001
# - PostgreSQL: localhost:5432
# - Redis: localhost:6379
# - MailHog UI: http://localhost:8025
```

#### Option B: Manual PostgreSQL Setup
```bash
# Start PostgreSQL locally
# Create database: cns
# Create user: cns with password: cns_pass

# Run database migrations
alembic upgrade head

# Start the services
uvicorn continuous_notifications:app --port 8000 --reload &
uvicorn cns_db_admin:app --port 8001 --reload &
```

## Database Schema

### Tables Created

#### `alerts`
- Stores all alert records with maritime-specific fields
- Supports both generic and maritime alerts
- Includes XAI explanation data and fusion results

#### `deliveries`
- Tracks delivery attempts for each alert
- Records success/failure and retry counts
- Links to alerts via alert_id

#### `templates`
- Manages notification templates for different channels
- Supports HTML email, SMS, and webhook templates
- Version control with created/updated timestamps

#### `recipients`
- Manages notification recipients with filtering
- Supports severity and threat type filters
- Channel-specific addressing (email, SMS, webhook)

## API Usage

### Admin API (Port 8001)

All admin endpoints require API key authentication via `X-API-Key` header.

#### Template Management
```bash
# Create email template
curl -X POST http://localhost:8001/admin/templates \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key" \
  -d '{
    \"name\": \"maritime_alert_email\",
    \"channel\": \"email\",
    \"template_content\": \"<h1>Maritime Alert</h1><p>Threat: {{threat_type}}</p>\",
    \"description\": \"Maritime security email template\"
  }'

# List templates
curl http://localhost:8001/admin/templates -H \"X-API-Key: your-api-key\"

# Update template
curl -X PUT http://localhost:8001/admin/templates/1 \
  -H \"Content-Type: application/json\" \
  -H \"X-API-Key: your-api-key\" \
  -d '{\"is_active\": false}'
```

#### Recipient Management
```bash
# Create recipient with filters
curl -X POST http://localhost:8001/admin/recipients \
  -H \"Content-Type: application/json\" \
  -H \"X-API-Key: your-api-key\" \
  -d '{
    \"name\": \"Security Team\",
    \"channel\": \"email\",
    \"address\": \"security@maritime.com\",
    \"severity_filter\": [\"critical\", \"high\"],
    \"threat_type_filter\": [\"underwater_explosion\", \"submarine\"]
  }'

# List active recipients
curl \"http://localhost:8001/admin/recipients?is_active=true\" \
  -H \"X-API-Key: your-api-key\"
```

#### Alert History
```bash
# View recent alerts
curl \"http://localhost:8001/admin/alerts?limit=50\" \
  -H \"X-API-Key: your-api-key\"

# Filter by severity
curl \"http://localhost:8001/admin/alerts?severity=critical\" \
  -H \"X-API-Key: your-api-key\"

# Get specific alert
curl http://localhost:8001/admin/alerts/maritime_123 \
  -H \"X-API-Key: your-api-key\"
```

#### Statistics
```bash
# Admin health with statistics
curl http://localhost:8001/admin/health -H \"X-API-Key: your-api-key\"

# Alert statistics
curl http://localhost:8001/admin/stats/alerts -H \"X-API-Key: your-api-key\"
```

## Integration with Notification System

### Database Integration Functions

The `cns_db_admin.py` provides utility functions for integration:

```python
# Store alert in database
await store_alert_async({
    \"alert_id\": \"maritime_001\",
    \"source\": \"sonar_array\",
    \"threat_type\": \"submarine\",
    \"confidence\": \"0.85\",
    \"severity\": \"critical\"
})

# Store delivery result
await store_delivery_async({
    \"alert_id\": \"maritime_001\",
    \"channel\": \"email\",
    \"recipient\": \"security@maritime.com\",
    \"success\": True
})

# Get templates for channel
templates = await get_templates_async(\"email\")

# Get filtered recipients
recipients = await get_recipients_async(
    channel=\"email\",
    severity=\"critical\",
    threat_type=\"submarine\"
)
```

### Enhanced Notification Service

Update your `continuous_notifications.py` to integrate with the database:

```python
from cns_db_admin import store_alert_async, store_delivery_async, get_recipients_async

async def _process_alert(alert: Alert, background_tasks: BackgroundTasks):
    # Store alert in database
    alert_data = alert.dict()
    alert_data[\"alert_id\"] = alert.id or f\"alert_{int(time.time())}\"
    await store_alert_async(alert_data)
    
    # Get recipients from database
    recipients = await get_recipients_async(
        severity=alert.severity,
        threat_type=getattr(alert, 'threat_type', None)
    )
    
    # Process delivery and store results
    for result in delivery_results:
        await store_delivery_async({
            \"alert_id\": alert_data[\"alert_id\"],
            \"channel\": result.channel,
            \"recipient\": result.recipient,
            \"success\": result.success,
            \"info\": result.info
        })
```

## Database Migrations

### Using Alembic

```bash
# Generate new migration
alembic revision --autogenerate -m \"Add new column\"

# Apply migrations
alembic upgrade head

# Downgrade to previous version
alembic downgrade -1

# Show current revision
alembic current

# Show migration history
alembic history
```

### Manual Migration Example

```python
# In alembic/versions/002_add_priority_column.py
def upgrade() -> None:
    op.add_column('alerts', sa.Column('priority', sa.Integer(), nullable=True))
    op.create_index('ix_alerts_priority', 'alerts', ['priority'])

def downgrade() -> None:
    op.drop_index('ix_alerts_priority', table_name='alerts')
    op.drop_column('alerts', 'priority')
```

## Security Considerations

### API Key Management
- Use strong, randomly generated API keys
- Rotate keys regularly
- Store keys securely (environment variables, not in code)
- Use different keys for different environments

### Database Security
- Use strong database passwords
- Enable SSL/TLS for database connections
- Restrict database access to application servers only
- Regular database backups and security updates

### Production Deployment
```bash
# Use environment-specific settings
export DATABASE_URL=\"postgresql+asyncpg://user:pass@prod-db:5432/cns\"
export ADMIN_API_KEY=\"$(openssl rand -hex 32)\"

# Run with production WSGI server
gunicorn cns_db_admin:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8001
```

## Monitoring and Maintenance

### Health Checks
```bash
# Check admin API health
curl http://localhost:8001/admin/health -H \"X-API-Key: your-api-key\"

# Monitor database performance
curl http://localhost:8001/admin/stats/alerts -H \"X-API-Key: your-api-key\"
```

### Database Maintenance
```sql
-- Check database size
SELECT pg_database_size('cns');

-- Monitor table sizes
SELECT schemaname,tablename,attname,n_distinct,correlation 
FROM pg_stats WHERE tablename = 'alerts';

-- Clean old records (example)
DELETE FROM deliveries WHERE delivered_at < NOW() - INTERVAL '30 days';
```

## Troubleshooting

### Common Issues

1. **Database Connection Failed**
   - Check DATABASE_URL format
   - Verify PostgreSQL is running
   - Check network connectivity

2. **Migration Errors**
   - Check alembic.ini configuration
   - Verify database permissions
   - Review migration script syntax

3. **API Key Authentication Failed**
   - Verify X-API-Key header is set
   - Check ADMIN_API_KEY environment variable
   - Ensure no trailing spaces in key

4. **Performance Issues**
   - Add database indexes for frequently queried columns
   - Implement connection pooling
   - Monitor query performance with EXPLAIN

### Debug Mode
```bash
# Enable debug logging
export DEBUG=true
export LOG_LEVEL=DEBUG

# Run with verbose database logging
uvicorn cns_db_admin:app --log-level debug
```

## Next Steps

1. **Web UI**: Create a web interface for template and recipient management
2. **Authentication**: Implement OAuth2 or JWT authentication
3. **Monitoring**: Add metrics collection (Prometheus/Grafana)
4. **Scaling**: Implement database read replicas for high availability
5. **Testing**: Add comprehensive test suite for database operations