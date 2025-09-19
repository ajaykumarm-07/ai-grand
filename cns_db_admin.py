"""
Backend upgrade: Async SQLAlchemy models + Alembic migration + Admin endpoints
Features added:
- Async SQLAlchemy (1.4+/2.0 style) + asyncpg for Postgres
- Models: Alert, Delivery, Template, Recipient
- CRUD admin endpoints to manage templates and recipients (protected by simple API key auth)
- DB initialization helper and example Alembic env + initial migration guidance

How to use:
- pip install sqlalchemy[asyncio] asyncpg alembic fastapi uvicorn pydantic
- Update DATABASE_URL in .env (example: postgresql+asyncpg://cns:cns_pass@db:5432/cns)
- Run Alembic init/migrate (instructions below)
- Run the FastAPI app

This file is meant as a single-file example `cns_db_admin.py` to add to the project. For production, split into modules.
"""

import os
import asyncio
from typing import List, Optional, Dict, Any
from datetime import datetime

from fastapi import FastAPI, Depends, HTTPException, Security, BackgroundTasks
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel, Field

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy import (
    Column, Integer, String, Text, TIMESTAMP, Boolean, JSON, func, ForeignKey, Table,
    select, insert, update, delete
)

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+asyncpg://cns:cns_pass@db:5432/cns")
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "changeme")

Base = declarative_base()

# -----------------------------
# Models
# -----------------------------
class AlertModel(Base):
    __tablename__ = "alerts"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_id = Column(String(255), unique=True, nullable=False, index=True)
    source = Column(String(255), nullable=False)
    metric = Column(String(255), nullable=False)
    value = Column(Text)  # Can store JSON or string
    severity = Column(String(50), nullable=False)
    details = Column(JSON)
    channels = Column(JSON)  # List of channels
    template_overrides = Column(JSON)  # Channel -> template overrides
    
    # Maritime specific fields
    threat_type = Column(String(255))
    confidence = Column(String(50))  # Store as string to handle various formats
    location = Column(JSON)  # {lat, lon, depth}
    vessel_id = Column(String(255))
    mmsi = Column(String(20))
    sensor_ids = Column(JSON)  # List of sensor IDs
    environment = Column(JSON)  # Environmental context
    fusion_data = Column(JSON)  # Multi-sensor fusion results
    xai_explanation = Column(JSON)  # Explainable AI insights
    
    created_at = Column(TIMESTAMP, server_default=func.now())
    processed_at = Column(TIMESTAMP)
    status = Column(String(50), default="pending")  # pending, processed, failed


class DeliveryModel(Base):
    __tablename__ = "deliveries"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_id = Column(String(255), ForeignKey("alerts.alert_id"), nullable=False)
    channel = Column(String(50), nullable=False)
    recipient = Column(String(500), nullable=False)  # email, phone, webhook URL
    success = Column(Boolean, nullable=False)
    info = Column(Text)  # Error message or success details
    retry_count = Column(Integer, default=0)
    delivered_at = Column(TIMESTAMP, server_default=func.now())


class TemplateModel(Base):
    __tablename__ = "templates"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), unique=True, nullable=False)
    channel = Column(String(50), nullable=False)  # email, sms, webhook
    template_content = Column(Text, nullable=False)
    description = Column(Text)
    is_active = Column(Boolean, default=True)
    created_at = Column(TIMESTAMP, server_default=func.now())
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now())


class RecipientModel(Base):
    __tablename__ = "recipients"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), nullable=False)
    channel = Column(String(50), nullable=False)  # email, sms, webhook
    address = Column(String(500), nullable=False)  # email, phone, webhook URL
    severity_filter = Column(JSON)  # List of severities to receive
    threat_type_filter = Column(JSON)  # List of threat types to receive
    is_active = Column(Boolean, default=True)
    created_at = Column(TIMESTAMP, server_default=func.now())
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now())


# -----------------------------
# Pydantic Models
# -----------------------------
class AlertCreate(BaseModel):
    alert_id: str
    source: str
    metric: str
    value: Any
    severity: str
    details: Optional[Dict[str, Any]] = None
    channels: Optional[List[str]] = ["webhook", "email"]
    template_overrides: Optional[Dict[str, str]] = None
    
    # Maritime fields
    threat_type: Optional[str] = None
    confidence: Optional[str] = None
    location: Optional[Dict[str, float]] = None
    vessel_id: Optional[str] = None
    mmsi: Optional[str] = None
    sensor_ids: Optional[List[str]] = None
    environment: Optional[Dict[str, Any]] = None
    fusion_data: Optional[Dict[str, Any]] = None
    xai_explanation: Optional[Dict[str, Any]] = None


class AlertResponse(BaseModel):
    id: int
    alert_id: str
    source: str
    metric: str
    value: Any
    severity: str
    details: Optional[Dict[str, Any]]
    channels: Optional[List[str]]
    template_overrides: Optional[Dict[str, str]]
    threat_type: Optional[str]
    confidence: Optional[str]
    location: Optional[Dict[str, float]]
    vessel_id: Optional[str]
    mmsi: Optional[str]
    sensor_ids: Optional[List[str]]
    environment: Optional[Dict[str, Any]]
    fusion_data: Optional[Dict[str, Any]]
    xai_explanation: Optional[Dict[str, Any]]
    created_at: datetime
    processed_at: Optional[datetime]
    status: str

    class Config:
        from_attributes = True


class DeliveryCreate(BaseModel):
    alert_id: str
    channel: str
    recipient: str
    success: bool
    info: Optional[str] = None
    retry_count: Optional[int] = 0


class DeliveryResponse(BaseModel):
    id: int
    alert_id: str
    channel: str
    recipient: str
    success: bool
    info: Optional[str]
    retry_count: int
    delivered_at: datetime

    class Config:
        from_attributes = True


class TemplateCreate(BaseModel):
    name: str
    channel: str
    template_content: str
    description: Optional[str] = None
    is_active: Optional[bool] = True


class TemplateUpdate(BaseModel):
    name: Optional[str] = None
    channel: Optional[str] = None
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
    name: Optional[str] = None
    channel: Optional[str] = None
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
# Database Setup
# -----------------------------
engine: Optional[AsyncEngine] = None
async_session: Optional[sessionmaker] = None


async def init_db():
    """Initialize database connection"""
    global engine, async_session
    
    engine = create_async_engine(
        DATABASE_URL,
        echo=True,  # Set to False in production
        pool_size=10,
        max_overflow=20,
    )
    
    async_session = sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False
    )
    
    # Create tables if they don't exist
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db() -> AsyncSession:
    """Dependency to get database session"""
    if not async_session:
        await init_db()
    
    async with async_session() as session:
        try:
            yield session
        finally:
            await session.close()


# -----------------------------
# Authentication
# -----------------------------
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def get_api_key(api_key: str = Security(api_key_header)):
    if api_key != ADMIN_API_KEY:
        raise HTTPException(
            status_code=403,
            detail="Invalid API key"
        )
    return api_key


# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI(title="CNS Database Admin API", version="1.0.0")


@app.on_event("startup")
async def startup_event():
    await init_db()


@app.on_event("shutdown")
async def shutdown_event():
    if engine:
        await engine.dispose()


# -----------------------------
# Alert Endpoints
# -----------------------------
@app.post("/admin/alerts", response_model=AlertResponse)
async def create_alert(
    alert: AlertCreate,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """Create a new alert record"""
    db_alert = AlertModel(**alert.dict())
    db.add(db_alert)
    await db.commit()
    await db.refresh(db_alert)
    return db_alert


@app.get("/admin/alerts", response_model=List[AlertResponse])
async def list_alerts(
    skip: int = 0,
    limit: int = 100,
    severity: Optional[str] = None,
    threat_type: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """List alerts with optional filtering"""
    query = select(AlertModel)
    
    if severity:
        query = query.where(AlertModel.severity == severity)
    if threat_type:
        query = query.where(AlertModel.threat_type == threat_type)
    
    query = query.offset(skip).limit(limit).order_by(AlertModel.created_at.desc())
    
    result = await db.execute(query)
    alerts = result.scalars().all()
    return alerts


@app.get("/admin/alerts/{alert_id}", response_model=AlertResponse)
async def get_alert(
    alert_id: str,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """Get a specific alert"""
    query = select(AlertModel).where(AlertModel.alert_id == alert_id)
    result = await db.execute(query)
    alert = result.scalar_one_or_none()
    
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    
    return alert


# -----------------------------
# Delivery Endpoints
# -----------------------------
@app.post("/admin/deliveries", response_model=DeliveryResponse)
async def create_delivery(
    delivery: DeliveryCreate,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """Record a delivery attempt"""
    db_delivery = DeliveryModel(**delivery.dict())
    db.add(db_delivery)
    await db.commit()
    await db.refresh(db_delivery)
    return db_delivery


@app.get("/admin/deliveries", response_model=List[DeliveryResponse])
async def list_deliveries(
    skip: int = 0,
    limit: int = 100,
    alert_id: Optional[str] = None,
    channel: Optional[str] = None,
    success: Optional[bool] = None,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """List delivery records with optional filtering"""
    query = select(DeliveryModel)
    
    if alert_id:
        query = query.where(DeliveryModel.alert_id == alert_id)
    if channel:
        query = query.where(DeliveryModel.channel == channel)
    if success is not None:
        query = query.where(DeliveryModel.success == success)
    
    query = query.offset(skip).limit(limit).order_by(DeliveryModel.delivered_at.desc())
    
    result = await db.execute(query)
    deliveries = result.scalars().all()
    return deliveries


# -----------------------------
# Template Management Endpoints
# -----------------------------
@app.post("/admin/templates", response_model=TemplateResponse)
async def create_template(
    template: TemplateCreate,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """Create a new notification template"""
    # Check if template name already exists
    existing = await db.execute(
        select(TemplateModel).where(TemplateModel.name == template.name)
    )
    if existing.scalar_one_or_none():
        raise HTTPException(status_code=400, detail="Template name already exists")
    
    db_template = TemplateModel(**template.dict())
    db.add(db_template)
    await db.commit()
    await db.refresh(db_template)
    return db_template


@app.get("/admin/templates", response_model=List[TemplateResponse])
async def list_templates(
    skip: int = 0,
    limit: int = 100,
    channel: Optional[str] = None,
    is_active: Optional[bool] = None,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """List notification templates"""
    query = select(TemplateModel)
    
    if channel:
        query = query.where(TemplateModel.channel == channel)
    if is_active is not None:
        query = query.where(TemplateModel.is_active == is_active)
    
    query = query.offset(skip).limit(limit).order_by(TemplateModel.created_at.desc())
    
    result = await db.execute(query)
    templates = result.scalars().all()
    return templates


@app.get("/admin/templates/{template_id}", response_model=TemplateResponse)
async def get_template(
    template_id: int,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """Get a specific template"""
    query = select(TemplateModel).where(TemplateModel.id == template_id)
    result = await db.execute(query)
    template = result.scalar_one_or_none()
    
    if not template:
        raise HTTPException(status_code=404, detail="Template not found")
    
    return template


@app.put("/admin/templates/{template_id}", response_model=TemplateResponse)
async def update_template(
    template_id: int,
    template_update: TemplateUpdate,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """Update a template"""
    query = select(TemplateModel).where(TemplateModel.id == template_id)
    result = await db.execute(query)
    template = result.scalar_one_or_none()
    
    if not template:
        raise HTTPException(status_code=404, detail="Template not found")
    
    # Update only provided fields
    update_data = template_update.dict(exclude_unset=True)
    for field, value in update_data.items():
        setattr(template, field, value)
    
    template.updated_at = func.now()
    await db.commit()
    await db.refresh(template)
    return template


@app.delete("/admin/templates/{template_id}")
async def delete_template(
    template_id: int,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """Delete a template"""
    query = select(TemplateModel).where(TemplateModel.id == template_id)
    result = await db.execute(query)
    template = result.scalar_one_or_none()
    
    if not template:
        raise HTTPException(status_code=404, detail="Template not found")
    
    await db.delete(template)
    await db.commit()
    return {"message": "Template deleted successfully"}


# -----------------------------
# Recipient Management Endpoints
# -----------------------------
@app.post("/admin/recipients", response_model=RecipientResponse)
async def create_recipient(
    recipient: RecipientCreate,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """Create a new notification recipient"""
    db_recipient = RecipientModel(**recipient.dict())
    db.add(db_recipient)
    await db.commit()
    await db.refresh(db_recipient)
    return db_recipient


@app.get("/admin/recipients", response_model=List[RecipientResponse])
async def list_recipients(
    skip: int = 0,
    limit: int = 100,
    channel: Optional[str] = None,
    is_active: Optional[bool] = None,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """List notification recipients"""
    query = select(RecipientModel)
    
    if channel:
        query = query.where(RecipientModel.channel == channel)
    if is_active is not None:
        query = query.where(RecipientModel.is_active == is_active)
    
    query = query.offset(skip).limit(limit).order_by(RecipientModel.created_at.desc())
    
    result = await db.execute(query)
    recipients = result.scalars().all()
    return recipients


@app.get("/admin/recipients/{recipient_id}", response_model=RecipientResponse)
async def get_recipient(
    recipient_id: int,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """Get a specific recipient"""
    query = select(RecipientModel).where(RecipientModel.id == recipient_id)
    result = await db.execute(query)
    recipient = result.scalar_one_or_none()
    
    if not recipient:
        raise HTTPException(status_code=404, detail="Recipient not found")
    
    return recipient


@app.put("/admin/recipients/{recipient_id}", response_model=RecipientResponse)
async def update_recipient(
    recipient_id: int,
    recipient_update: RecipientUpdate,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """Update a recipient"""
    query = select(RecipientModel).where(RecipientModel.id == recipient_id)
    result = await db.execute(query)
    recipient = result.scalar_one_or_none()
    
    if not recipient:
        raise HTTPException(status_code=404, detail="Recipient not found")
    
    # Update only provided fields
    update_data = recipient_update.dict(exclude_unset=True)
    for field, value in update_data.items():
        setattr(recipient, field, value)
    
    recipient.updated_at = func.now()
    await db.commit()
    await db.refresh(recipient)
    return recipient


@app.delete("/admin/recipients/{recipient_id}")
async def delete_recipient(
    recipient_id: int,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """Delete a recipient"""
    query = select(RecipientModel).where(RecipientModel.id == recipient_id)
    result = await db.execute(query)
    recipient = result.scalar_one_or_none()
    
    if not recipient:
        raise HTTPException(status_code=404, detail="Recipient not found")
    
    await db.delete(recipient)
    await db.commit()
    return {"message": "Recipient deleted successfully"}


# -----------------------------
# Health and Stats Endpoints
# -----------------------------
@app.get("/admin/health")
async def admin_health(
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """Admin health check with database statistics"""
    try:
        # Test database connection
        await db.execute(select(1))
        
        # Get statistics
        alerts_count = await db.execute(select(func.count(AlertModel.id)))
        deliveries_count = await db.execute(select(func.count(DeliveryModel.id)))
        templates_count = await db.execute(select(func.count(TemplateModel.id)))
        recipients_count = await db.execute(select(func.count(RecipientModel.id)))
        
        # Get recent delivery success rate
        recent_deliveries = await db.execute(
            select(func.count(DeliveryModel.id), DeliveryModel.success)
            .group_by(DeliveryModel.success)
        )
        delivery_stats = {row[1]: row[0] for row in recent_deliveries.fetchall()}
        
        return {
            "status": "healthy",
            "database": "connected",
            "statistics": {
                "total_alerts": alerts_count.scalar(),
                "total_deliveries": deliveries_count.scalar(),
                "total_templates": templates_count.scalar(),
                "total_recipients": recipients_count.scalar(),
                "delivery_success_rate": delivery_stats.get(True, 0) / max(sum(delivery_stats.values()), 1)
            }
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "database": "disconnected",
            "error": str(e)
        }


@app.get("/admin/stats/alerts")
async def alert_stats(
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(get_api_key)
):
    """Get alert statistics"""
    # Alerts by severity
    severity_stats = await db.execute(
        select(AlertModel.severity, func.count(AlertModel.id))
        .group_by(AlertModel.severity)
    )
    
    # Alerts by threat type
    threat_stats = await db.execute(
        select(AlertModel.threat_type, func.count(AlertModel.id))
        .where(AlertModel.threat_type.isnot(None))
        .group_by(AlertModel.threat_type)
    )
    
    # Recent alerts (last 24 hours)
    recent_alerts = await db.execute(
        select(func.count(AlertModel.id))
        .where(AlertModel.created_at >= func.now() - func.interval('1 day'))
    )
    
    return {
        "by_severity": {row[0]: row[1] for row in severity_stats.fetchall()},
        "by_threat_type": {row[0]: row[1] for row in threat_stats.fetchall()},
        "recent_24h": recent_alerts.scalar()
    }


# -----------------------------
# Utility Functions for Integration
# -----------------------------
async def store_alert_async(alert_data: dict) -> int:
    """Utility function to store alert in database"""
    if not async_session:
        await init_db()
    
    async with async_session() as session:
        db_alert = AlertModel(**alert_data)
        session.add(db_alert)
        await session.commit()
        await session.refresh(db_alert)
        return db_alert.id


async def store_delivery_async(delivery_data: dict) -> int:
    """Utility function to store delivery result in database"""
    if not async_session:
        await init_db()
    
    async with async_session() as session:
        db_delivery = DeliveryModel(**delivery_data)
        session.add(db_delivery)
        await session.commit()
        await session.refresh(db_delivery)
        return db_delivery.id


async def get_templates_async(channel: Optional[str] = None) -> List[dict]:
    """Utility function to get active templates"""
    if not async_session:
        await init_db()
    
    async with async_session() as session:
        query = select(TemplateModel).where(TemplateModel.is_active == True)
        if channel:
            query = query.where(TemplateModel.channel == channel)
        
        result = await session.execute(query)
        templates = result.scalars().all()
        return [
            {
                "name": t.name,
                "channel": t.channel,
                "template_content": t.template_content,
                "description": t.description
            }
            for t in templates
        ]


async def get_recipients_async(
    channel: Optional[str] = None,
    severity: Optional[str] = None,
    threat_type: Optional[str] = None
) -> List[dict]:
    """Utility function to get active recipients with filtering"""
    if not async_session:
        await init_db()
    
    async with async_session() as session:
        query = select(RecipientModel).where(RecipientModel.is_active == True)
        if channel:
            query = query.where(RecipientModel.channel == channel)
        
        result = await session.execute(query)
        recipients = result.scalars().all()
        
        # Filter by severity and threat type
        filtered_recipients = []
        for recipient in recipients:
            if severity and recipient.severity_filter:
                if severity not in recipient.severity_filter:
                    continue
            
            if threat_type and recipient.threat_type_filter:
                if threat_type not in recipient.threat_type_filter:
                    continue
            
            filtered_recipients.append({
                "name": recipient.name,
                "channel": recipient.channel,
                "address": recipient.address
            })
        
        return filtered_recipients


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)