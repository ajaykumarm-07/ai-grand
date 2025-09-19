# CNS Authentication & Role-Based Access Control

## Overview

The CNS Authentication API provides secure API key management with role-based access control (RBAC) for the Enhanced Continuous Notification System. This system ensures that only authorized users can access specific resources based on their assigned roles.

## Features

### ✅ **Security Features**
- **API Key Hashing**: Keys are hashed with a pepper for secure storage
- **Role-Based Access Control**: Three distinct roles with different permissions
- **SQL Injection Protection**: Uses SQLAlchemy ORM queries exclusively
- **Environment-Based Configuration**: All secrets stored in environment variables
- **Audit Logging**: Last used timestamps and creation tracking

### ✅ **Role System**
- **Admin**: Full access (read, write, delete, manage users, manage API keys)
- **Editor**: Read and write access to resources
- **Viewer**: Read-only access to resources

### ✅ **API Key Management**
- Create, list, update, and revoke API keys
- Bootstrap admin key created automatically
- Secure key generation with 32-byte random tokens
- Prevent self-revocation of keys

## Quick Start

### 1. Install Dependencies
```bash
pip install fastapi "sqlalchemy[asyncio]" asyncpg pydantic uvicorn
```

### 2. Environment Configuration
```bash
# Copy environment template
cp .env.example .env

# Configure authentication settings in .env
DATABASE_URL=postgresql+asyncpg://cns:cns_pass@localhost:5432/cns
APP_KEY_PEPPER=your-super-secret-random-pepper-string-here
DEFAULT_ADMIN_KEY_NAME=bootstrap-admin
```

### 3. Run Authentication Service

#### Option A: Docker Compose (Recommended)
```bash
# Start all services including authentication
docker-compose up --build

# Services available:
# - Notification API: http://localhost:8000
# - Admin API: http://localhost:8001  
# - Auth API: http://localhost:8020
# - PostgreSQL: localhost:5432
```

#### Option B: Standalone
```bash
# Run database migrations first
alembic upgrade head

# Start authentication service
uvicorn cns_auth_roles:app --reload --port 8020

# On startup, you'll see the bootstrap admin key:
# 🔑 Default admin API key created: cns_ABC123...
# ⚠️  Store this key securely - it won't be shown again!
```

## Role System

### Role Definitions

| Role | Permissions | Use Cases |
|------|-------------|-----------|
| **Admin** | `read`, `write`, `delete`, `manage_users`, `manage_api_keys` | System administrators, DevOps |
| **Editor** | `read`, `write` | Security analysts, operators |
| **Viewer** | `read` | Monitoring, reporting, auditors |

### Permission Mapping
```python
ROLE_PERMISSIONS = {
    "admin": {"read", "write", "delete", "manage_users", "manage_api_keys"},
    "editor": {"read", "write"},
    "viewer": {"read"}
}
```

## API Usage

### Authentication

All protected endpoints require the `X-API-Key` header:
```bash
curl -H "X-API-Key: cns_your_api_key_here" http://localhost:8020/auth/me
```

### User Information

#### Get Current User Info
```bash
curl -H "X-API-Key: cns_ABC123..." http://localhost:8020/auth/me
```

**Response:**
```json
{
  "api_key_name": "bootstrap-admin",
  "role": "admin",
  "permissions": ["read", "write", "delete", "manage_users", "manage_api_keys"]
}
```

#### List Available Roles
```bash
curl -H "X-API-Key: cns_ABC123..." http://localhost:8020/auth/roles
```

### API Key Management (Admin Only)

#### Create New API Key
```bash
curl -X POST http://localhost:8020/auth/api-keys \
  -H "Content-Type: application/json" \
  -H "X-API-Key: cns_ABC123..." \
  -d '{
    "name": "security-team",
    "role": "editor",
    "description": "API key for security team operations"
  }'
```

**Response:**
```json
{
  "key_info": {
    "id": 2,
    "name": "security-team",
    "role": "editor",
    "active": true,
    "created_at": "2024-01-02T12:00:00Z",
    "created_by": "bootstrap-admin",
    "description": "API key for security team operations"
  },
  "api_key": "cns_XYZ789..."
}
```

⚠️ **Important**: The `api_key` value is only shown once at creation time!

#### List API Keys
```bash
# List active keys only
curl -H "X-API-Key: cns_ABC123..." http://localhost:8020/auth/api-keys

# Include inactive keys
curl -H "X-API-Key: cns_ABC123..." "http://localhost:8020/auth/api-keys?include_inactive=true"
```

#### Update API Key
```bash
curl -X PUT http://localhost:8020/auth/api-keys/2 \
  -H "Content-Type: application/json" \
  -H "X-API-Key: cns_ABC123..." \
  -d '{
    "description": "Updated description",
    "active": false
  }'
```

#### Revoke API Key
```bash
curl -X DELETE http://localhost:8020/auth/api-keys/2 \
  -H "X-API-Key: cns_ABC123..."
```

### Protected Endpoints Examples

#### Admin Only
```bash
curl -H "X-API-Key: cns_ABC123..." http://localhost:8020/protected/admin-only
```

#### Editor or Admin (Write Permission)
```bash
curl -H "X-API-Key: cns_XYZ789..." http://localhost:8020/protected/editor-or-admin
```

#### Any Authenticated User
```bash
curl -H "X-API-Key: cns_viewer_key..." http://localhost:8020/protected/any-authenticated
```

### System Statistics (Admin Only)
```bash
curl -H "X-API-Key: cns_ABC123..." http://localhost:8020/system/stats
```

**Response:**
```json
{
  "total_api_keys": 3,
  "active_api_keys": 2,
  "keys_by_role": {
    "admin": 1,
    "editor": 1,
    "viewer": 0
  },
  "available_roles": ["admin", "editor", "viewer"],
  "permissions_by_role": {
    "admin": ["read", "write", "delete", "manage_users", "manage_api_keys"],
    "editor": ["read", "write"],
    "viewer": ["read"]
  }
}
```

## Integration with CNS Services

### Protecting CNS Endpoints

You can integrate the authentication system with your existing CNS services:

```python
from cns_auth_roles import get_current_api_key, require_permission, require_admin

# Example protected CNS endpoint
@app.get("/cns/alerts")
async def list_alerts(current_key: APIKeyModel = Depends(require_permission("read"))):
    # Any authenticated user can read alerts
    return {"alerts": [...]}

@app.post("/cns/alerts") 
async def create_alert(current_key: APIKeyModel = Depends(require_permission("write"))):
    # Only editor or admin can create alerts
    return {"message": "Alert created"}

@app.delete("/cns/alerts/{alert_id}")
async def delete_alert(alert_id: str, current_key: APIKeyModel = Depends(require_admin)):
    # Only admin can delete alerts
    return {"message": f"Alert {alert_id} deleted"}
```

### Example Integration Script

```python
# Example: Integrate with existing cns_db_admin.py
from cns_auth_roles import get_current_api_key, require_permission

# Update existing admin endpoints
@app.get("/admin/alerts")
async def list_alerts(
    current_key: APIKeyModel = Depends(require_permission("read")),
    db: AsyncSession = Depends(get_db)
):
    # Now requires authentication with read permission
```

## Security Best Practices

### Environment Variables
```bash
# Use strong, random pepper value
APP_KEY_PEPPER=$(openssl rand -base64 32)

# Store securely in production
export APP_KEY_PEPPER="your-super-secret-pepper-here"
```

### API Key Management
1. **Store Keys Securely**: Use secure credential management
2. **Rotate Keys Regularly**: Create new keys and revoke old ones
3. **Principle of Least Privilege**: Assign minimal required role
4. **Monitor Usage**: Track `last_used_at` timestamps
5. **Audit Access**: Log all authentication attempts

### Production Deployment
```bash
# Generate secure pepper
export APP_KEY_PEPPER="$(openssl rand -base64 32)"

# Use production database
export DATABASE_URL="postgresql+asyncpg://user:pass@prod-db:5432/cns"

# Run with production ASGI server
gunicorn cns_auth_roles:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8020
```

## Database Schema

### api_keys Table
```sql
CREATE TABLE api_keys (
    id SERIAL PRIMARY KEY,
    name VARCHAR NOT NULL,
    hashed_key VARCHAR NOT NULL UNIQUE,
    role VARCHAR NOT NULL,
    active BOOLEAN DEFAULT true,
    created_at TIMESTAMP DEFAULT now(),
    last_used_at TIMESTAMP,
    created_by VARCHAR,
    description VARCHAR
);

-- Indexes for performance
CREATE INDEX ix_api_keys_name ON api_keys(name);
CREATE INDEX ix_api_keys_role ON api_keys(role);
CREATE INDEX ix_api_keys_active ON api_keys(active);
```

### Migration Commands
```bash
# Apply authentication migration
alembic upgrade head

# Create new migration
alembic revision --autogenerate -m "Add new auth feature"
```

## Error Handling

### Common HTTP Status Codes

| Code | Description | Cause |
|------|-------------|-------|
| `401` | Unauthorized | Missing or invalid API key |
| `403` | Forbidden | Valid key but insufficient permissions |
| `404` | Not Found | API key or resource doesn't exist |
| `400` | Bad Request | Invalid request data |

### Example Error Responses

#### Missing API Key
```json
{
  "detail": "API key required"
}
```

#### Insufficient Permissions
```json
{
  "detail": "Permission 'write' required. Your role 'viewer' has: ['read']"
}
```

#### Invalid API Key
```json
{
  "detail": "Invalid or inactive API key"
}
```

## Testing

### Test Script
```bash
#!/bin/bash
# Test authentication endpoints

# Set your admin API key
ADMIN_KEY="cns_your_bootstrap_admin_key_here"
BASE_URL="http://localhost:8020"

echo "Testing authentication system..."

# Test user info
echo "1. Getting user info..."
curl -s -H "X-API-Key: $ADMIN_KEY" "$BASE_URL/auth/me" | jq .

# Test creating editor key
echo "2. Creating editor API key..."
EDITOR_RESPONSE=$(curl -s -X POST "$BASE_URL/auth/api-keys" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $ADMIN_KEY" \
  -d '{"name": "test-editor", "role": "editor"}')

EDITOR_KEY=$(echo $EDITOR_RESPONSE | jq -r '.api_key')
echo "Editor key created: $EDITOR_KEY"

# Test editor permissions
echo "3. Testing editor permissions..."
curl -s -H "X-API-Key: $EDITOR_KEY" "$BASE_URL/protected/editor-or-admin" | jq .

# Test permission denial
echo "4. Testing permission denial (editor trying admin endpoint)..."
curl -s -H "X-API-Key: $EDITOR_KEY" "$BASE_URL/protected/admin-only" | jq .

echo "Authentication tests completed!"
```

## Monitoring

### Health Checks
```bash
# Public health check
curl http://localhost:8020/health

# Authenticated system stats
curl -H "X-API-Key: cns_ABC123..." http://localhost:8020/system/stats
```

### Log Monitoring
- Monitor API key usage via `last_used_at` timestamps
- Track failed authentication attempts
- Alert on multiple failed attempts from same source

### Metrics to Track
- Active API keys by role
- Authentication success/failure rates
- Permission denial attempts
- Key creation/revocation events

## Troubleshooting

### Common Issues

1. **"API key required" Error**
   - Check `X-API-Key` header is set
   - Verify header name matches `API_KEY_HEADER_NAME`

2. **"Invalid or inactive API key" Error**
   - Check key is active in database
   - Verify `APP_KEY_PEPPER` matches what was used to create key
   - Check for typos in API key value

3. **"Permission denied" Error**
   - Check user role and required permissions
   - Verify role assignments are correct

4. **Bootstrap Admin Key Not Working**
   - Check `APP_KEY_PEPPER` environment variable
   - Restart service to regenerate if needed
   - Check database for existing admin keys

### Debug Mode
```bash
# Enable debug logging
export LOG_LEVEL=DEBUG

# Run with verbose output
uvicorn cns_auth_roles:app --log-level debug --port 8020
```

## Next Steps

1. **Web UI**: Create admin interface for key management
2. **LDAP/OAuth Integration**: Connect to enterprise authentication
3. **Session Management**: Add session tokens for web applications
4. **Rate Limiting**: Add per-key rate limiting
5. **Audit Logging**: Enhanced audit trail with detailed logs
6. **Multi-Factor Authentication**: Add MFA for admin operations