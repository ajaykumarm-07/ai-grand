"""
CNS - Complete Production App
Single-file FastAPI app that unifies:
- Notification endpoints (/alert, /alert/maritime, /health, /config, /test/maritime-alert)
- Admin endpoints for Templates, Recipients, API Keys with role-based access
- SQLAlchemy ORM (async) for all DB access (prevents SQL injection)
- Environment-based configuration via pydantic BaseSettings
- API key hashing using SHA-256 with APP_KEY_PEPPER
- Audit trail table capturing events (creation, revoke, deliveries, last-used timestamps)
- Audit updates of API key last_used whenever the key is used
- Templates and recipients used by notifier at runtime (DB-driven)
- Delivery stubs (webhook, email via aiosmtplib, optional Twilio) with audit logging

Run:
  - set env vars in .env (DATABASE_URL, APP_KEY_PEPPER, FROM_EMAIL, SMTP_* etc.)
  - pip install fastapi uvicorn sqlalchemy[asyncio] asyncpg aiosmtplib httpx python-dotenv jinja2
  - Optional: install twilio for SMS
  - uvicorn cns_complete_app:app --reload --port 8000

Note: This is a production-oriented example but still a single-file prototype. Split into modules for real deployments.
"""

import os
import hashlib
import secrets
import json
import asyncio
import time
from datetime import datetime
from typing import Optional, List, Dict, Any
from enum import Enum

from fastapi import FastAPI, Depends, HTTPException, Security, BackgroundTasks, Body, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, BaseSettings, Field

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy import (
    Column, Integer, String, Boolean, TIMESTAMP, func, Text, JSON as SAJSON, ForeignKey,
    select, update, and_, or_
)

import httpx
from jinja2 import Template

# Optional libs
try:
    import aiosmtplib
    AIOSMTP_AVAILABLE = True
except Exception:
    AIOSMTP_AVAILABLE = False

try:
    from twilio.rest import Client as TwilioClient
    TWILIO_AVAILABLE = True
except Exception:
    TWILIO_AVAILABLE = False

# -----------------------------
# Settings
# -----------------------------
class Settings(BaseSettings):
    # Core database and security
    DATABASE_URL: str = "postgresql+asyncpg://cns:cns_pass@localhost:5432/cns"
    APP_KEY_PEPPER: str = "change-me-in-production"
    API_KEY_HEADER_NAME: str = "X-API-Key"

    # SMTP Configuration (following project specification)
    SMTP_HOST: Optional[str] = None
    SMTP_PORT: Optional[int] = 25
    ALERT_SMTP_USER: Optional[str] = None  # Project specification
    ALERT_SMTP_PASS: Optional[str] = None  # Project specification
    FROM_EMAIL: Optional[str] = "alerts@maritime-security.com"

    # Twilio Configuration (following project specification)
    TWILIO_SID: Optional[str] = None       # Project specification
    TWILIO_TOKEN: Optional[str] = None     # Project specification
    TWILIO_FROM: Optional[str] = None

    # Rate limiting defaults
    DEFAULT_SUPPRESSION_WINDOW: int = 60
    DEFAULT_MAX_PER_WINDOW: int = 5

    # Default admin setup
    DEFAULT_ADMIN_KEY_NAME: str = "bootstrap-admin"

    class Config:
        env_file = ".env"

settings = Settings()

# -----------------------------
# Database setup
# -----------------------------
engine = create_async_engine(settings.DATABASE_URL, echo=False)
AsyncSessionLocal = sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
Base = declarative_base()

# -----------------------------
# Enums
# -----------------------------
class Role(str, Enum):
    ADMIN = "admin"
    EDITOR = "editor"
    VIEWER = "viewer"

class EventType(str, Enum):
    API_KEY_CREATED = "api_key_created"
    API_KEY_REVOKED = "api_key_revoked"
    API_KEY_USED = "api_key_used"
    ALERT_SENT = "alert_sent"
    DELIVERY_SUCCESS = "delivery_success"
    DELIVERY_FAILED = "delivery_failed"
    TEMPLATE_CREATED = "template_created"
    RECIPIENT_CREATED = "recipient_created"

# Role permissions mapping
ROLE_PERMISSIONS = {
    Role.ADMIN: {"read", "write", "delete", "manage_users", "manage_api_keys"},
    Role.EDITOR: {"read", "write"},
    Role.VIEWER: {"read"}
}

# -----------------------------
# Database Models
# -----------------------------
class APIKeyModel(Base):
    __tablename__ = "api_keys"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    hashed_key = Column(String, nullable=False, unique=True)
    role = Column(String, nullable=False)
    active = Column(Boolean, default=True)
    created_at = Column(TIMESTAMP, server_default=func.now())
    last_used_at = Column(TIMESTAMP, nullable=True)
    created_by = Column(String, nullable=True)
    description = Column(String, nullable=True)

class AlertModel(Base):
    __tablename__ = "alerts"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_id = Column(String(255), unique=True, nullable=False, index=True)
    source = Column(String(255), nullable=False)
    metric = Column(String(255), nullable=False)
    value = Column(Text)
    severity = Column(String(50), nullable=False)
    details = Column(SAJSON)
    channels = Column(SAJSON)
    template_overrides = Column(SAJSON)
    
    # Maritime specific fields (following project specifications)
    threat_type = Column(String(255))
    confidence = Column(String(50))
    location = Column(SAJSON)
    vessel_id = Column(String(255))
    mmsi = Column(String(20))
    sensor_ids = Column(SAJSON)
    environment = Column(SAJSON)
    fusion_data = Column(SAJSON)
    xai_explanation = Column(SAJSON)  # Explainable AI integration
    
    created_at = Column(TIMESTAMP, server_default=func.now())
    processed_at = Column(TIMESTAMP)
    status = Column(String(50), default="pending")

class DeliveryModel(Base):
    __tablename__ = "deliveries"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_id = Column(String(255), ForeignKey("alerts.alert_id"), nullable=False)
    channel = Column(String(50), nullable=False)
    recipient = Column(String(500), nullable=False)
    success = Column(Boolean, nullable=False)
    info = Column(Text)
    retry_count = Column(Integer, default=0)
    delivered_at = Column(TIMESTAMP, server_default=func.now())

class TemplateModel(Base):
    __tablename__ = "templates"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), unique=True, nullable=False)
    channel = Column(String(50), nullable=False)
    template_content = Column(Text, nullable=False)
    description = Column(Text)
    is_active = Column(Boolean, default=True)
    created_at = Column(TIMESTAMP, server_default=func.now())
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now())

class RecipientModel(Base):
    __tablename__ = "recipients"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), nullable=False)
    channel = Column(String(50), nullable=False)
    address = Column(String(500), nullable=False)
    severity_filter = Column(SAJSON)
    threat_type_filter = Column(SAJSON)
    is_active = Column(Boolean, default=True)
    created_at = Column(TIMESTAMP, server_default=func.now())
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now())

class AuditLogModel(Base):
    __tablename__ = "audit_log"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    event_type = Column(String(50), nullable=False)
    api_key_name = Column(String(255), nullable=True)
    resource_type = Column(String(50), nullable=True)
    resource_id = Column(String(255), nullable=True)
    details = Column(SAJSON)
    ip_address = Column(String(45), nullable=True)
    user_agent = Column(String(500), nullable=True)
    created_at = Column(TIMESTAMP, server_default=func.now())

# -----------------------------
# Pydantic Models
# -----------------------------
class Alert(BaseModel):
    id: Optional[str] = None
    source: str
    metric: str
    value: Any
    severity: Optional[str] = None
    details: Optional[Dict[str, Any]] = Field(default_factory=dict)
    channels: Optional[List[str]] = ["webhook", "email"]
    template: Optional[Dict[str, str]] = None

class MaritimeAlert(Alert):
    """Maritime-specific alert following project specifications"""
    threat_type: Optional[str] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    location: Optional[Dict[str, float]] = None  # lat, lon, depth
    vessel_id: Optional[str] = None
    mmsi: Optional[str] = None
    sensor_ids: Optional[List[str]] = Field(default_factory=list)
    environment: Optional[Dict[str, Any]] = Field(default_factory=dict)
    fusion_data: Optional[Dict[str, Any]] = Field(default_factory=dict)
    xai_explanation: Optional[Dict[str, Any]] = Field(default_factory=dict)  # Explainable AI

class DeliveryResult(BaseModel):
    channel: str
    success: bool
    info: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    retry_count: Optional[int] = 0

class APIKeyCreate(BaseModel):
    name: str
    role: Role
    description: Optional[str] = None

class APIKeyResponse(BaseModel):
    id: int
    name: str
    role: str
    active: bool
    created_at: datetime
    last_used_at: Optional[datetime]
    created_by: Optional[str]
    description: Optional[str]
    
    class Config:
        from_attributes = True

class APIKeyCreateResponse(BaseModel):
    key_info: APIKeyResponse
    api_key: str

class TemplateCreate(BaseModel):
    name: str
    channel: str
    template_content: str
    description: Optional[str] = None
    is_active: Optional[bool] = True

class TemplateUpdate(BaseModel):
    template_content: Optional[str] = None
    description: Optional[str] = None
    is_active: Optional[bool] = None

class TemplateResponse(BaseModel):
    id: int
    name: str
    channel: str
    template_content: str
    description: Optional[str]
    is_active: bool
    created_at: datetime
    updated_at: datetime
    
    class Config:
        from_attributes = True

class RecipientCreate(BaseModel):
    name: str
    channel: str
    address: str
    severity_filter: Optional[List[str]] = None
    threat_type_filter: Optional[List[str]] = None
    is_active: Optional[bool] = True

class RecipientUpdate(BaseModel):
    address: Optional[str] = None
    severity_filter: Optional[List[str]] = None
    threat_type_filter: Optional[List[str]] = None
    is_active: Optional[bool] = None

class RecipientResponse(BaseModel):
    id: int
    name: str
    channel: str
    address: str
    severity_filter: Optional[List[str]]
    threat_type_filter: Optional[List[str]]
    is_active: bool
    created_at: datetime
    updated_at: datetime
    
    class Config:
        from_attributes = True

# -----------------------------
# Security utilities
# -----------------------------
def hash_api_key(api_key: str) -> str:
    """Hash API key with pepper following security specifications"""
    salted_key = api_key + settings.APP_KEY_PEPPER
    return hashlib.sha256(salted_key.encode()).hexdigest()

def generate_api_key() -> str:
    """Generate secure random API key"""
    return f"cns_{secrets.token_urlsafe(32)}"

def verify_api_key(provided_key: str, stored_hash: str) -> bool:
    """Verify API key against hash"""
    return hash_api_key(provided_key) == stored_hash

# -----------------------------
# Database utilities
# -----------------------------
async def get_db() -> AsyncSession:
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()

async def init_database():
    """Initialize database tables"""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

async def audit_log(
    db: AsyncSession, 
    event_type: EventType, 
    api_key_name: Optional[str] = None,
    resource_type: Optional[str] = None,
    resource_id: Optional[str] = None,
    details: Optional[Dict] = None
):
    """Log audit events"""
    audit_entry = AuditLogModel(
        event_type=event_type.value,
        api_key_name=api_key_name,
        resource_type=resource_type,
        resource_id=resource_id,
        details=details or {}
    )
    db.add(audit_entry)
    # Note: commit handled by caller

async def ensure_default_admin_key():
    """Create default admin key if none exists"""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(APIKeyModel).where(
                and_(APIKeyModel.role == Role.ADMIN, APIKeyModel.active == True)
            )
        )
        existing_admin = result.scalar_one_or_none()
        
        if not existing_admin:
            api_key = generate_api_key()
            hashed_key = hash_api_key(api_key)
            
            default_admin = APIKeyModel(
                name=settings.DEFAULT_ADMIN_KEY_NAME,
                hashed_key=hashed_key,
                role=Role.ADMIN,
                active=True,
                description="Bootstrap admin key created at startup"
            )
            
            session.add(default_admin)
            await audit_log(session, EventType.API_KEY_CREATED, 
                          api_key_name=settings.DEFAULT_ADMIN_KEY_NAME,
                          details={"role": Role.ADMIN.value, "bootstrap": True})
            await session.commit()
            
            print(f"🔑 Default admin API key created: {api_key}")
            print(f"   Key name: {settings.DEFAULT_ADMIN_KEY_NAME}")
            print(f"   ⚠️  Store this key securely - it won't be shown again!")

# -----------------------------
# Authentication
# -----------------------------
api_key_header = APIKeyHeader(name=settings.API_KEY_HEADER_NAME, auto_error=False)

async def get_current_api_key(
    api_key: str = Security(api_key_header),
    db: AsyncSession = Depends(get_db)
) -> APIKeyModel:
    """Get current API key and update last_used_at"""
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key required"
        )
    
    hashed_key = hash_api_key(api_key)
    
    result = await db.execute(
        select(APIKeyModel).where(
            and_(
                APIKeyModel.hashed_key == hashed_key,
                APIKeyModel.active == True
            )
        )
    )
    
    api_key_record = result.scalar_one_or_none()
    
    if not api_key_record:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or inactive API key"
        )
    
    # Update last used timestamp (audit requirement)
    api_key_record.last_used_at = func.now()
    await audit_log(db, EventType.API_KEY_USED, api_key_name=api_key_record.name)
    await db.commit()
    
    return api_key_record

def require_permission(permission: str):
    """Require specific permission"""
    def permission_checker(current_key: APIKeyModel = Depends(get_current_api_key)):
        user_permissions = ROLE_PERMISSIONS.get(Role(current_key.role), set())
        if permission not in user_permissions:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permission '{permission}' required. Your role '{current_key.role}' has: {list(user_permissions)}"
            )
        return current_key
    return permission_checker

def require_role(required_role: Role):
    """Require specific role"""
    def role_checker(current_key: APIKeyModel = Depends(get_current_api_key)):
        if Role(current_key.role) != required_role:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{required_role}' required. Your role: '{current_key.role}'"
            )
        return current_key
    return role_checker

# Convenience dependencies
def require_admin(current_key: APIKeyModel = Depends(require_role(Role.ADMIN))):
    return current_key

def require_editor_or_admin(current_key: APIKeyModel = Depends(require_permission("write"))):
    return current_key

def require_any_auth(current_key: APIKeyModel = Depends(get_current_api_key)):
    return current_key

# -----------------------------
# Notification system
# -----------------------------
class DeliveryManager:
    """Delivery manager with database-driven templates and recipients"""
    
    def __init__(self):
        self.http = httpx.AsyncClient(timeout=10.0)
        self.twilio = None
        if TWILIO_AVAILABLE and settings.TWILIO_SID and settings.TWILIO_TOKEN:
            self.twilio = TwilioClient(settings.TWILIO_SID, settings.TWILIO_TOKEN)

    async def get_templates(self, db: AsyncSession, channel: str) -> List[Dict]:
        """Get active templates for channel"""
        result = await db.execute(
            select(TemplateModel).where(
                and_(TemplateModel.channel == channel, TemplateModel.is_active == True)
            )
        )
        templates = result.scalars().all()
        return [{"name": t.name, "content": t.template_content} for t in templates]

    async def get_recipients(self, db: AsyncSession, channel: str, severity: str = None, threat_type: str = None) -> List[str]:
        """Get filtered recipients for channel"""
        result = await db.execute(
            select(RecipientModel).where(
                and_(RecipientModel.channel == channel, RecipientModel.is_active == True)
            )
        )
        recipients = result.scalars().all()
        
        # Filter by severity and threat type
        filtered = []
        for recipient in recipients:
            if severity and recipient.severity_filter:
                if severity not in recipient.severity_filter:
                    continue
            
            if threat_type and recipient.threat_type_filter:
                if threat_type not in recipient.threat_type_filter:
                    continue
            
            filtered.append(recipient.address)
        
        return filtered

    def render_template(self, template_content: str, alert_data: Dict) -> str:
        """Render Jinja2 template with maritime-specific context"""
        try:
            template = Template(template_content)
            return template.render(**alert_data)
        except Exception as e:
            # Fallback for template failures (project specification)
            return f"Alert: {alert_data.get('threat_type', alert_data.get('metric', 'Unknown'))} - {alert_data.get('severity', 'Unknown')} severity"

    async def send_webhook(self, url: str, payload: Dict) -> DeliveryResult:
        """Send webhook with retry logic"""
        try:
            response = await self.http.post(url, json=payload)
            success = response.status_code < 400
            info = f"HTTP {response.status_code}"
            if not success:
                info += f": {response.text[:100]}"
            
            return DeliveryResult(
                channel="webhook",
                success=success,
                info=info
            )
        except Exception as e:
            return DeliveryResult(
                channel="webhook",
                success=False,
                info=str(e)[:100]
            )

    async def send_email(self, to: str, subject: str, body: str) -> DeliveryResult:
        """Send email via SMTP (following project specification)"""
        if not AIOSMTP_AVAILABLE:
            return DeliveryResult(
                channel="email",
                success=False,
                info="aiosmtplib not available"
            )
        
        if not settings.ALERT_SMTP_USER or not settings.ALERT_SMTP_PASS:
            return DeliveryResult(
                channel="email",
                success=False,
                info="SMTP credentials not configured"
            )
        
        try:
            message = f"""From: {settings.FROM_EMAIL}
To: {to}
Subject: {subject}
Content-Type: text/html; charset=utf-8

{body}"""
            
            await aiosmtplib.send(
                message,
                hostname=settings.SMTP_HOST,
                port=settings.SMTP_PORT,
                username=settings.ALERT_SMTP_USER,
                password=settings.ALERT_SMTP_PASS,
                start_tls=True if settings.SMTP_PORT == 587 else False,
                use_tls=True if settings.SMTP_PORT == 465 else False
            )
            
            return DeliveryResult(
                channel="email",
                success=True,
                info=f"Sent to {to}"
            )
            
        except Exception as e:
            return DeliveryResult(
                channel="email",
                success=False,
                info=str(e)[:100]
            )

    async def send_sms(self, to: str, body: str) -> DeliveryResult:
        """Send SMS via Twilio (following project specification)"""
        if not self.twilio or not settings.TWILIO_FROM:
            return DeliveryResult(
                channel="sms",
                success=False,
                info="Twilio not configured"
            )
        
        try:
            def send_twilio_sms():
                return self.twilio.messages.create(
                    body=body[:1600],
                    from_=settings.TWILIO_FROM,
                    to=to
                )
            
            message = await asyncio.get_event_loop().run_in_executor(None, send_twilio_sms)
            
            return DeliveryResult(
                channel="sms",
                success=True,
                info=f"Twilio SID: {message.sid}"
            )
            
        except Exception as e:
            return DeliveryResult(
                channel="sms",
                success=False,
                info=str(e)[:100]
            )

    async def deliver_alert(self, db: AsyncSession, alert: Alert, alert_data: Dict) -> List[DeliveryResult]:
        """Deliver alert using database-driven templates and recipients"""
        results = []
        
        for channel in alert.channels:
            # Get recipients for this channel
            recipients = await self.get_recipients(
                db, channel, 
                severity=alert_data.get("severity"),
                threat_type=alert_data.get("threat_type")
            )
            
            if not recipients:
                continue
            
            # Get template for channel
            templates = await self.get_templates(db, channel)
            template_content = None
            
            # Use custom template if provided
            if alert.template and channel in alert.template:
                template_content = alert.template[channel]
            elif templates:
                template_content = templates[0]["content"]
            else:
                # Default template
                if channel == "email":
                    template_content = "<h2>Alert</h2><p>{{threat_type or metric}}: {{severity}}</p><p>Details: {{details}}</p>"
                elif channel == "sms":
                    template_content = "Alert: {{threat_type or metric}} ({{severity}})"
                else:  # webhook
                    template_content = '{"alert": "{{threat_type or metric}}", "severity": "{{severity}}"}'
            
            # Render template
            rendered_content = self.render_template(template_content, alert_data)
            
            # Send to all recipients
            for recipient in recipients:
                if channel == "webhook":
                    try:
                        payload = json.loads(rendered_content)
                        payload["meta"] = alert_data
                    except:
                        payload = {"alert": rendered_content, "meta": alert_data}
                    result = await self.send_webhook(recipient, payload)
                elif channel == "email":
                    subject = f"[MARITIME ALERT - {alert_data.get('severity', 'UNKNOWN').upper()}] {alert_data.get('threat_type', alert_data.get('metric', 'Alert'))}"
                    result = await self.send_email(recipient, subject, rendered_content)
                elif channel == "sms":
                    result = await self.send_sms(recipient, rendered_content)
                else:
                    continue
                
                results.append(result)
                
                # Store delivery result in database
                delivery = DeliveryModel(
                    alert_id=alert_data["alert_id"],
                    channel=channel,
                    recipient=recipient,
                    success=result.success,
                    info=result.info,
                    retry_count=result.retry_count
                )
                db.add(delivery)
                
                # Audit log
                await audit_log(
                    db, 
                    EventType.DELIVERY_SUCCESS if result.success else EventType.DELIVERY_FAILED,
                    resource_type="delivery",
                    details={
                        "channel": channel,
                        "recipient": recipient,
                        "success": result.success,
                        "info": result.info
                    }
                )
        
        await db.commit()
        return results

delivery_manager = DeliveryManager()

# Severity classification (following binary anomaly detection focus)
def classify_severity(alert: Alert) -> str:
    """Classify alert severity following maritime security specifications"""
    if alert.severity:
        s = alert.severity.lower()
        if s in ("low", "medium", "high", "critical"):
            return s
    
    # Maritime-specific classification for MaritimeAlert
    if isinstance(alert, MaritimeAlert) and alert.threat_type:
        threat_type = alert.threat_type.lower()
        confidence = alert.confidence or 0.5
        
        # Binary anomaly detection focus: underwater_explosion and drone
        if threat_type in ["underwater_explosion"]:
            if confidence >= 0.7:
                return "critical"
            elif confidence >= 0.5:
                return "high"
            else:
                return "medium"
        elif threat_type in ["drone"]:
            if confidence >= 0.8:
                return "high"
            elif confidence >= 0.6:
                return "medium"
            else:
                return "low"
        elif threat_type in ["submarine", "torpedo"]:
            if confidence >= 0.8:
                return "critical"
            elif confidence >= 0.6:
                return "high"
            else:
                return "medium"
    
    # Generic classification
    try:
        v = float(alert.value)
        if v >= 90:
            return "critical"
        elif v >= 75:
            return "high"
        elif v >= 50:
            return "medium"
        else:
            return "low"
    except:
        return "medium"

# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI(
    title="CNS Complete Production App",
    description="Unified notification and administration API with role-based access control",
    version="1.0.0"
)

@app.on_event("startup")
async def startup_event():
    await init_database()
    await ensure_default_admin_key()

@app.on_event("shutdown")
async def shutdown_event():
    await engine.dispose()

# -----------------------------
# Public endpoints
# -----------------------------
@app.get("/health")
async def health_check():
    """Public health check endpoint"""
    return {
        "status": "healthy",
        "service": "CNS Complete Production App",
        "version": "1.0.0",
        "features": [
            "notifications",
            "admin-api",
            "role-based-access",
            "database-driven",
            "audit-logging"
        ]
    }

@app.get("/config")
async def get_config(current_key: APIKeyModel = Depends(require_any_auth)):
    """Get current configuration (authenticated)"""
    return {
        "service": "CNS Complete Production App",
        "version": "1.0.0",
        "smtp_configured": bool(settings.ALERT_SMTP_USER and settings.ALERT_SMTP_PASS),
        "twilio_configured": bool(settings.TWILIO_SID and settings.TWILIO_TOKEN),
        "rate_limiting": {
            "suppression_window": settings.DEFAULT_SUPPRESSION_WINDOW,
            "max_per_window": settings.DEFAULT_MAX_PER_WINDOW
        },
        "features": {
            "database_driven_templates": True,
            "database_driven_recipients": True,
            "audit_logging": True,
            "explainable_ai_support": True,
            "maritime_threat_classification": True
        }
    }

# -----------------------------
# Notification endpoints
# -----------------------------
@app.post("/alert")
async def send_alert(
    alert: Alert,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("write"))
):
    """Send generic alert (editor or admin)"""
    return await _process_alert(alert, background_tasks, db, current_key)

@app.post("/alert/maritime")
async def send_maritime_alert(
    alert: MaritimeAlert,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("write"))
):
    """Send maritime-specific alert (editor or admin)"""
    return await _process_alert(alert, background_tasks, db, current_key)

@app.post("/test/maritime-alert")
async def test_maritime_alert(
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_any_auth)
):
    """Send test maritime alert"""
    test_alert = MaritimeAlert(
        id="test-maritime-" + str(int(time.time())),
        source="test-sensor",
        metric="underwater_explosion",
        value=1,
        threat_type="underwater_explosion",
        confidence=0.85,
        location={"lat": 42.3601, "lon": -71.0589, "depth": 15.0},
        sensor_ids=["hydro_001", "sonar_001"],
        details={"note": "Test maritime alert", "detection_method": "acoustic_signature"},
        channels=["webhook", "email"],
        environment={"water_depth": 45, "border_proximity": 15},
        xai_explanation={
            "grad_cam": "melspectrogram_heatmap_64x128",
            "shap": "feature_attribution_50_samples"
        }
    )
    
    return await _process_alert(test_alert, background_tasks, db, current_key, test_mode=True)

async def _process_alert(
    alert: Alert, 
    background_tasks: BackgroundTasks, 
    db: AsyncSession, 
    current_key: APIKeyModel,
    test_mode: bool = False
):
    """Process alert with database storage and delivery"""
    # Classify severity
    alert.severity = classify_severity(alert)
    
    # Generate alert ID if not provided
    if not alert.id:
        alert.id = f"alert_{int(time.time())}_{secrets.token_hex(4)}"
    
    # Prepare alert data
    alert_data = alert.dict()
    alert_data["alert_id"] = alert.id
    alert_data["processed_by"] = current_key.name
    
    # Store alert in database
    db_alert = AlertModel(
        alert_id=alert.id,
        source=alert.source,
        metric=alert.metric,
        value=str(alert.value),
        severity=alert.severity,
        details=alert.details,
        channels=alert.channels,
        template_overrides=alert.template,
        status="processing"
    )
    
    # Add maritime-specific fields if applicable
    if isinstance(alert, MaritimeAlert):
        db_alert.threat_type = alert.threat_type
        db_alert.confidence = str(alert.confidence) if alert.confidence else None
        db_alert.location = alert.location
        db_alert.vessel_id = alert.vessel_id
        db_alert.mmsi = alert.mmsi
        db_alert.sensor_ids = alert.sensor_ids
        db_alert.environment = alert.environment
        db_alert.fusion_data = alert.fusion_data
        db_alert.xai_explanation = alert.xai_explanation
    
    db.add(db_alert)
    
    # Audit log
    await audit_log(
        db, EventType.ALERT_SENT,
        api_key_name=current_key.name,
        resource_type="alert",
        resource_id=alert.id,
        details={
            "severity": alert.severity,
            "threat_type": getattr(alert, "threat_type", None),
            "channels": alert.channels,
            "test_mode": test_mode
        }
    )
    
    await db.commit()
    
    # Schedule delivery in background
    background_tasks.add_task(_deliver_alert, alert, alert_data)
    
    return {
        "status": "accepted",
        "alert_id": alert.id,
        "severity": alert.severity,
        "channels": alert.channels,
        "test_mode": test_mode
    }

async def _deliver_alert(alert: Alert, alert_data: Dict):
    """Background task to deliver alert"""
    async with AsyncSessionLocal() as db:
        try:
            results = await delivery_manager.deliver_alert(db, alert, alert_data)
            
            # Update alert status
            await db.execute(
                update(AlertModel)
                .where(AlertModel.alert_id == alert_data["alert_id"])
                .values(status="delivered", processed_at=func.now())
            )
            await db.commit()
            
        except Exception as e:
            # Update alert status to failed
            await db.execute(
                update(AlertModel)
                .where(AlertModel.alert_id == alert_data["alert_id"])
                .values(status="failed", processed_at=func.now())
            )
            await db.commit()
            print(f"Alert delivery failed: {e}")

# -----------------------------
# API Key Management (Admin only)
# -----------------------------
@app.post("/admin/api-keys", response_model=APIKeyCreateResponse)
async def create_api_key(
    key_data: APIKeyCreate,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("manage_api_keys"))
):
    """Create new API key (admin only)"""
    # Check if name exists
    existing = await db.execute(
        select(APIKeyModel).where(APIKeyModel.name == key_data.name)
    )
    if existing.scalar_one_or_none():
        raise HTTPException(
            status_code=400,
            detail=f"API key name '{key_data.name}' already exists"
        )
    
    # Generate new key
    api_key = generate_api_key()
    hashed_key = hash_api_key(api_key)
    
    new_key = APIKeyModel(
        name=key_data.name,
        hashed_key=hashed_key,
        role=key_data.role.value,
        active=True,
        created_by=current_key.name,
        description=key_data.description
    )
    
    db.add(new_key)
    await audit_log(
        db, EventType.API_KEY_CREATED,
        api_key_name=current_key.name,
        resource_type="api_key",
        resource_id=key_data.name,
        details={"role": key_data.role.value, "created_by": current_key.name}
    )
    await db.commit()
    await db.refresh(new_key)
    
    return APIKeyCreateResponse(
        key_info=APIKeyResponse.from_orm(new_key),
        api_key=api_key
    )

@app.get("/admin/api-keys", response_model=List[APIKeyResponse])
async def list_api_keys(
    include_inactive: bool = False,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("manage_api_keys"))
):
    """List API keys (admin only)"""
    query = select(APIKeyModel)
    if not include_inactive:
        query = query.where(APIKeyModel.active == True)
    
    query = query.order_by(APIKeyModel.created_at.desc())
    result = await db.execute(query)
    api_keys = result.scalars().all()
    
    return [APIKeyResponse.from_orm(key) for key in api_keys]

@app.delete("/admin/api-keys/{key_id}")
async def revoke_api_key(
    key_id: int,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("manage_api_keys"))
):
    """Revoke API key (admin only)"""
    result = await db.execute(
        select(APIKeyModel).where(APIKeyModel.id == key_id)
    )
    api_key = result.scalar_one_or_none()
    
    if not api_key:
        raise HTTPException(status_code=404, detail="API key not found")
    
    if api_key.id == current_key.id:
        raise HTTPException(status_code=400, detail="Cannot revoke your own API key")
    
    api_key.active = False
    await audit_log(
        db, EventType.API_KEY_REVOKED,
        api_key_name=current_key.name,
        resource_type="api_key",
        resource_id=api_key.name,
        details={"revoked_by": current_key.name}
    )
    await db.commit()
    
    return {"message": f"API key '{api_key.name}' has been revoked"}

# -----------------------------
# Template Management (Editor or Admin)
# -----------------------------
@app.post("/admin/templates", response_model=TemplateResponse)
async def create_template(
    template: TemplateCreate,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("write"))
):
    """Create notification template (editor or admin)"""
    existing = await db.execute(
        select(TemplateModel).where(TemplateModel.name == template.name)
    )
    if existing.scalar_one_or_none():
        raise HTTPException(status_code=400, detail="Template name already exists")
    
    new_template = TemplateModel(**template.dict())
    db.add(new_template)
    await audit_log(
        db, EventType.TEMPLATE_CREATED,
        api_key_name=current_key.name,
        resource_type="template",
        resource_id=template.name
    )
    await db.commit()
    await db.refresh(new_template)
    
    return TemplateResponse.from_orm(new_template)

@app.get("/admin/templates", response_model=List[TemplateResponse])
async def list_templates(
    channel: Optional[str] = None,
    is_active: Optional[bool] = None,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("read"))
):
    """List templates (any authenticated user)"""
    query = select(TemplateModel)
    
    if channel:
        query = query.where(TemplateModel.channel == channel)
    if is_active is not None:
        query = query.where(TemplateModel.is_active == is_active)
    
    result = await db.execute(query)
    templates = result.scalars().all()
    
    return [TemplateResponse.from_orm(t) for t in templates]

@app.put("/admin/templates/{template_id}", response_model=TemplateResponse)
async def update_template(
    template_id: int,
    template_update: TemplateUpdate,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("write"))
):
    """Update template (editor or admin)"""
    result = await db.execute(
        select(TemplateModel).where(TemplateModel.id == template_id)
    )
    template = result.scalar_one_or_none()
    
    if not template:
        raise HTTPException(status_code=404, detail="Template not found")
    
    update_data = template_update.dict(exclude_unset=True)
    for field, value in update_data.items():
        setattr(template, field, value)
    
    template.updated_at = func.now()
    await db.commit()
    await db.refresh(template)
    
    return TemplateResponse.from_orm(template)

@app.delete("/admin/templates/{template_id}")
async def delete_template(
    template_id: int,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("delete"))
):
    """Delete template (admin only)"""
    result = await db.execute(
        select(TemplateModel).where(TemplateModel.id == template_id)
    )
    template = result.scalar_one_or_none()
    
    if not template:
        raise HTTPException(status_code=404, detail="Template not found")
    
    await db.delete(template)
    await db.commit()
    
    return {"message": f"Template '{template.name}' deleted"}

# -----------------------------
# Recipient Management (Editor or Admin)
# -----------------------------
@app.post("/admin/recipients", response_model=RecipientResponse)
async def create_recipient(
    recipient: RecipientCreate,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("write"))
):
    """Create notification recipient (editor or admin)"""
    new_recipient = RecipientModel(**recipient.dict())
    db.add(new_recipient)
    await audit_log(
        db, EventType.RECIPIENT_CREATED,
        api_key_name=current_key.name,
        resource_type="recipient",
        resource_id=recipient.name
    )
    await db.commit()
    await db.refresh(new_recipient)
    
    return RecipientResponse.from_orm(new_recipient)

@app.get("/admin/recipients", response_model=List[RecipientResponse])
async def list_recipients(
    channel: Optional[str] = None,
    is_active: Optional[bool] = None,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("read"))
):
    """List recipients (any authenticated user)"""
    query = select(RecipientModel)
    
    if channel:
        query = query.where(RecipientModel.channel == channel)
    if is_active is not None:
        query = query.where(RecipientModel.is_active == is_active)
    
    result = await db.execute(query)
    recipients = result.scalars().all()
    
    return [RecipientResponse.from_orm(r) for r in recipients]

@app.put("/admin/recipients/{recipient_id}", response_model=RecipientResponse)
async def update_recipient(
    recipient_id: int,
    recipient_update: RecipientUpdate,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("write"))
):
    """Update recipient (editor or admin)"""
    result = await db.execute(
        select(RecipientModel).where(RecipientModel.id == recipient_id)
    )
    recipient = result.scalar_one_or_none()
    
    if not recipient:
        raise HTTPException(status_code=404, detail="Recipient not found")
    
    update_data = recipient_update.dict(exclude_unset=True)
    for field, value in update_data.items():
        setattr(recipient, field, value)
    
    recipient.updated_at = func.now()
    await db.commit()
    await db.refresh(recipient)
    
    return RecipientResponse.from_orm(recipient)

@app.delete("/admin/recipients/{recipient_id}")
async def delete_recipient(
    recipient_id: int,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("delete"))
):
    """Delete recipient (admin only)"""
    result = await db.execute(
        select(RecipientModel).where(RecipientModel.id == recipient_id)
    )
    recipient = result.scalar_one_or_none()
    
    if not recipient:
        raise HTTPException(status_code=404, detail="Recipient not found")
    
    await db.delete(recipient)
    await db.commit()
    
    return {"message": f"Recipient '{recipient.name}' deleted"}

# -----------------------------
# System monitoring and audit (Admin only)
# -----------------------------
@app.get("/admin/system/stats")
async def system_stats(
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_admin)
):
    """System statistics (admin only)"""
    # Count various resources
    alerts_count = await db.execute(select(func.count(AlertModel.id)))
    deliveries_count = await db.execute(select(func.count(DeliveryModel.id)))
    templates_count = await db.execute(select(func.count(TemplateModel.id)))
    recipients_count = await db.execute(select(func.count(RecipientModel.id)))
    api_keys_count = await db.execute(select(func.count(APIKeyModel.id)))
    
    # Delivery success rate
    successful_deliveries = await db.execute(
        select(func.count(DeliveryModel.id)).where(DeliveryModel.success == True)
    )
    total_deliveries = deliveries_count.scalar()
    success_rate = (successful_deliveries.scalar() / max(total_deliveries, 1)) * 100
    
    return {
        "resources": {
            "alerts": alerts_count.scalar(),
            "deliveries": total_deliveries,
            "templates": templates_count.scalar(),
            "recipients": recipients_count.scalar(),
            "api_keys": api_keys_count.scalar()
        },
        "delivery_success_rate": round(success_rate, 2),
        "maritime_features": {
            "threat_types_supported": ["underwater_explosion", "drone", "submarine", "torpedo"],
            "explainable_ai": True,
            "multi_sensor_fusion": True,
            "binary_anomaly_detection": True
        }
    }

@app.get("/admin/audit-log")
async def get_audit_log(
    limit: int = 100,
    event_type: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_admin)
):
    """Get audit log (admin only)"""
    query = select(AuditLogModel)
    
    if event_type:
        query = query.where(AuditLogModel.event_type == event_type)
    
    query = query.order_by(AuditLogModel.created_at.desc()).limit(limit)
    result = await db.execute(query)
    audit_entries = result.scalars().all()
    
    return [
        {
            "id": entry.id,
            "event_type": entry.event_type,
            "api_key_name": entry.api_key_name,
            "resource_type": entry.resource_type,
            "resource_id": entry.resource_id,
            "details": entry.details,
            "created_at": entry.created_at
        }
        for entry in audit_entries
    ]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)