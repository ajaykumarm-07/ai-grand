# Enhanced Continuous Notification System - Docker Deployment

## Quick Start

### 1. Prerequisites
- Docker and Docker Compose installed
- Copy environment configuration:
```bash
cp .env.example .env
# Edit .env with your actual credentials
```

### 2. Build and Run
```bash
# Build and start all services
docker-compose up --build

# Run in background
docker-compose up -d --build

# View logs
docker-compose logs -f app
```

### 3. Access Services
- **Notification API**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health
- **MailHog Web UI**: http://localhost:8025 (for testing emails)
- **Redis**: localhost:6379

## Services

### App Service (cns-app)
- FastAPI application with enhanced notification system
- Supports webhook, email, and SMS delivery
- Maritime-specific threat classification
- Rate limiting with Redis
- Template system with Jinja2

### Redis Service (cns-redis)
- Distributed rate limiting
- Session storage
- Caching layer

### MailHog Service (cns-mailhog)
- SMTP server for development/testing
- Web interface to view sent emails
- No authentication required

## API Endpoints

### Core Endpoints
```bash
# Health check
curl http://localhost:8000/health

# Service info
curl http://localhost:8000/

# Configuration (no secrets)
curl http://localhost:8000/config

# Send generic alert
curl -X POST http://localhost:8000/alert \
  -H "Content-Type: application/json" \
  -d '{
    "source": "test-system",
    "metric": "cpu_usage",
    "value": 95,
    "channels": ["webhook", "email"]
  }'

# Send maritime alert
curl -X POST http://localhost:8000/alert/maritime \
  -H "Content-Type: application/json" \
  -d '{
    "source": "sonar-array-01",
    "metric": "underwater_explosion",
    "value": 1,
    "vessel_id": "UNKNOWN",
    "location": {"lat": 42.3601, "lon": -71.0589, "depth": 15.0},
    "mmsi": "123456789",
    "channels": ["webhook", "email", "sms"]
  }'

# Test maritime alert
curl -X POST http://localhost:8000/test/maritime-alert
```

## Configuration

### Environment Variables
Key environment variables for production deployment:

```bash
# SMTP (Required for email)
ALERT_SMTP_USER=your_smtp_username
ALERT_SMTP_PASS=your_smtp_password
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587

# Twilio (Optional for SMS)
TWILIO_SID=your_account_sid
TWILIO_TOKEN=your_auth_token
TWILIO_FROM=+1234567890

# Redis (Optional for distributed deployment)
REDIS_URL=redis://redis:6379/0

# Webhooks
MARITIME_PRIMARY_WEBHOOK=https://your-primary-webhook.com/alerts
WEBHOOK_TOKEN=your_bearer_token
```

## Development

### Local Development
```bash
# Install dependencies locally
pip install fastapi uvicorn httpx jinja2 aiosmtplib redis python-dotenv twilio

# Run without Docker
uvicorn continuous_notifications:app --reload --host 0.0.0.0 --port 8000
```

### Docker Development
```bash
# Build image
docker build -t cns-enhanced:latest .

# Run with custom environment
docker run --env-file .env -p 8000:8000 cns-enhanced:latest

# Run with volume mounting for development
docker run --env-file .env -p 8000:8000 -v $(pwd):/app cns-enhanced:latest
```

## Production Deployment

### Environment Considerations
- Use proper SMTP credentials (not MailHog)
- Configure Redis with persistence
- Set up proper logging and monitoring
- Use HTTPS for webhook endpoints
- Configure firewall rules

### Docker Swarm / Kubernetes
The application is designed to be stateless and can be deployed in:
- Docker Swarm clusters
- Kubernetes pods
- Cloud container services (AWS ECS, Google Cloud Run, etc.)

### Scaling
- Multiple app instances can share Redis for rate limiting
- Webhook delivery is asynchronous and scales horizontally
- Email/SMS delivery uses external services (SMTP/Twilio)

## Monitoring

### Health Checks
```bash
# Application health
curl http://localhost:8000/health

# Redis connectivity
docker-compose exec redis redis-cli ping

# View application logs
docker-compose logs -f app
```

### Metrics
- Delivery success/failure rates
- Rate limiting statistics
- Response times
- Error rates

## Troubleshooting

### Common Issues

1. **SMTP Connection Failed**
   - Check SMTP credentials in .env
   - Verify SMTP_HOST and SMTP_PORT
   - Test with MailHog first (port 1025)

2. **Redis Connection Failed**
   - Ensure Redis service is running
   - Check REDIS_URL configuration
   - Application falls back to in-memory if Redis unavailable

3. **Webhook Delivery Failed**
   - Check webhook endpoint accessibility
   - Verify webhook authentication
   - Review network connectivity

4. **Twilio SMS Failed**
   - Verify TWILIO_SID and TWILIO_TOKEN
   - Check TWILIO_FROM phone number
   - Ensure phone numbers include country code

### Debug Mode
```bash
# Enable debug logging
export DEBUG=true
export LOG_LEVEL=DEBUG

# View detailed logs
docker-compose logs -f app
```