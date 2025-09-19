"""
CNS - API Key Authentication, Role-Based Access, and Environment-based Configuration
Single-file example that upgrades the admin API with:
- API key management persisted in Postgres (create/list/revoke)
- Role-based access control (roles: admin, editor, viewer)
- API key hashing with a pepper from environment (so secrets are not in code)
- Environment-based configuration via pydantic BaseSettings
- SQL injection protection by using SQLAlchemy ORM queries only

How to use:
- Requirements: asyncpg, fastapi, sqlalchemy[asyncio], pydantic, uvicorn
  pip install fastapi "sqlalchemy[asyncio]" asyncpg pydantic uvicorn
- Set env vars (example below) or use a .env file (uvicorn will pick env)
- Run: uvicorn cns_auth_roles:app --reload --port 8020

Security notes:
- The API key value is shown only at creation time. Store it securely.
- Use a strong APP_KEY_PEPPER (random string) in production and keep it secret.

Example environment variables (do NOT commit secrets):
DATABASE_URL=postgresql+asyncpg://cns:cns_pass@db:5432/cns
APP_KEY_PEPPER=replace_with_strong_pepper_value
DEFAULT_ADMIN_KEY_NAME=bootstrap-admin

"""

import os
import secrets
import hashlib
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum

from fastapi import FastAPI, HTTPException, Depends, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, BaseSettings

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy import Column, Integer, String, Boolean, TIMESTAMP, func, select, and_

# -----------------------------
# Environment-based configuration
# -----------------------------
class Settings(BaseSettings):
    DATABASE_URL: str = "postgresql+asyncpg://cns:cns_pass@localhost:5432/cns"
    APP_KEY_PEPPER: str = "change-me-in-production-with-random-string"
    DEFAULT_ADMIN_KEY_NAME: Optional[str] = "bootstrap-admin"
    DEFAULT_ADMIN_ROLE: Optional[str] = "admin"
    API_KEY_HEADER_NAME: str = "X-API-Key"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()

# -----------------------------
# Database (async SQLAlchemy)
# -----------------------------
DATABASE_URL = settings.DATABASE_URL
engine = create_async_engine(DATABASE_URL, future=True)
AsyncSessionLocal = sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
Base = declarative_base()

# -----------------------------
# Enums and Constants
# -----------------------------
class Role(str, Enum):
    ADMIN = "admin"
    EDITOR = "editor"
    VIEWER = "viewer"

# Role permissions mapping
ROLE_PERMISSIONS = {
    Role.ADMIN: {"read", "write", "delete", "manage_users", "manage_api_keys"},
    Role.EDITOR: {"read", "write"},
    Role.VIEWER: {"read"}
}

# -----------------------------
# Models
# -----------------------------
class APIKeyModel(Base):
    __tablename__ = "api_keys"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    hashed_key = Column(String, nullable=False, unique=True)
    role = Column(String, nullable=False)  # admin / editor / viewer
    active = Column(Boolean, default=True)
    created_at = Column(TIMESTAMP, server_default=func.now())
    last_used_at = Column(TIMESTAMP, nullable=True)
    created_by = Column(String, nullable=True)  # API key name that created this key
    description = Column(String, nullable=True)

# -----------------------------
# Pydantic Models
# -----------------------------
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
    """Response when creating API key - includes the actual key value"""
    key_info: APIKeyResponse
    api_key: str  # Only shown once at creation

class APIKeyUpdate(BaseModel):
    active: Optional[bool] = None
    description: Optional[str] = None

class UserInfo(BaseModel):
    api_key_name: str
    role: str
    permissions: List[str]

# -----------------------------
# Security utilities
# -----------------------------
def hash_api_key(api_key: str) -> str:
    """Hash an API key with pepper for secure storage"""
    salted_key = api_key + settings.APP_KEY_PEPPER
    return hashlib.sha256(salted_key.encode()).hexdigest()

def generate_api_key() -> str:
    """Generate a secure random API key"""
    return f"cns_{secrets.token_urlsafe(32)}"

def verify_api_key(provided_key: str, stored_hash: str) -> bool:
    """Verify an API key against its hash"""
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

async def ensure_default_admin_key():
    """Create default admin key if none exists"""
    async with AsyncSessionLocal() as session:
        # Check if any admin keys exist
        result = await session.execute(
            select(APIKeyModel).where(
                and_(APIKeyModel.role == Role.ADMIN, APIKeyModel.active == True)
            )
        )
        existing_admin = result.scalar_one_or_none()
        
        if not existing_admin:
            # Create default admin key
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
            await session.commit()
            
            print(f"🔑 Default admin API key created: {api_key}")
            print(f"   Key name: {settings.DEFAULT_ADMIN_KEY_NAME}")
            print(f"   ⚠️  Store this key securely - it won't be shown again!")

# -----------------------------
# Authentication and Authorization
# -----------------------------
api_key_header = APIKeyHeader(name=settings.API_KEY_HEADER_NAME, auto_error=False)

async def get_current_api_key(
    api_key: str = Security(api_key_header),
    db: AsyncSession = Depends(get_db)
) -> APIKeyModel:
    """Get current API key from database and verify it"""
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key required"
        )
    
    # Hash the provided key for comparison
    hashed_key = hash_api_key(api_key)
    
    # Find the API key in database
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
    
    # Update last used timestamp
    api_key_record.last_used_at = func.now()
    await db.commit()
    
    return api_key_record

def require_permission(permission: str):
    """Decorator factory to require specific permission"""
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
    """Decorator factory to require specific role"""
    def role_checker(current_key: APIKeyModel = Depends(get_current_api_key)):
        if Role(current_key.role) != required_role:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{required_role}' required. Your role: '{current_key.role}'"
            )
        return current_key
    return role_checker

# Convenience dependency functions
def require_admin(current_key: APIKeyModel = Depends(require_role(Role.ADMIN))):
    return current_key

def require_editor_or_admin(current_key: APIKeyModel = Depends(require_permission("write"))):
    return current_key

def require_any_auth(current_key: APIKeyModel = Depends(get_current_api_key)):
    return current_key

# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI(
    title="CNS Authentication & Role Management API",
    description="API Key management with role-based access control for CNS",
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
# Authentication Endpoints
# -----------------------------
@app.get("/auth/me", response_model=UserInfo)
async def get_current_user(current_key: APIKeyModel = Depends(get_current_api_key)):
    """Get current user info and permissions"""
    permissions = list(ROLE_PERMISSIONS.get(Role(current_key.role), set()))
    return UserInfo(
        api_key_name=current_key.name,
        role=current_key.role,
        permissions=permissions
    )

@app.get("/auth/roles")
async def list_roles(current_key: APIKeyModel = Depends(require_any_auth)):
    """List available roles and their permissions"""
    return {
        "roles": {
            role.value: list(permissions) 
            for role, permissions in ROLE_PERMISSIONS.items()
        }
    }

# -----------------------------
# API Key Management Endpoints
# -----------------------------
@app.post("/auth/api-keys", response_model=APIKeyCreateResponse)
async def create_api_key(
    key_data: APIKeyCreate,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("manage_api_keys"))
):
    """Create a new API key (admin only)"""
    
    # Check if name already exists
    existing = await db.execute(
        select(APIKeyModel).where(APIKeyModel.name == key_data.name)
    )
    if existing.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"API key name '{key_data.name}' already exists"
        )
    
    # Generate new API key
    api_key = generate_api_key()
    hashed_key = hash_api_key(api_key)
    
    # Create database record
    new_key = APIKeyModel(
        name=key_data.name,
        hashed_key=hashed_key,
        role=key_data.role.value,
        active=True,
        created_by=current_key.name,
        description=key_data.description
    )
    
    db.add(new_key)
    await db.commit()
    await db.refresh(new_key)
    
    return APIKeyCreateResponse(
        key_info=APIKeyResponse.from_orm(new_key),
        api_key=api_key
    )

@app.get("/auth/api-keys", response_model=List[APIKeyResponse])
async def list_api_keys(
    include_inactive: bool = False,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("manage_api_keys"))
):
    """List all API keys (admin only)"""
    
    query = select(APIKeyModel)
    if not include_inactive:
        query = query.where(APIKeyModel.active == True)
    
    query = query.order_by(APIKeyModel.created_at.desc())
    
    result = await db.execute(query)
    api_keys = result.scalars().all()
    
    return [APIKeyResponse.from_orm(key) for key in api_keys]

@app.get("/auth/api-keys/{key_id}", response_model=APIKeyResponse)
async def get_api_key(
    key_id: int,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("manage_api_keys"))
):
    """Get specific API key details (admin only)"""
    
    result = await db.execute(
        select(APIKeyModel).where(APIKeyModel.id == key_id)
    )
    api_key = result.scalar_one_or_none()
    
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found"
        )
    
    return APIKeyResponse.from_orm(api_key)

@app.put("/auth/api-keys/{key_id}", response_model=APIKeyResponse)
async def update_api_key(
    key_id: int,
    key_update: APIKeyUpdate,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("manage_api_keys"))
):
    """Update API key (admin only)"""
    
    result = await db.execute(
        select(APIKeyModel).where(APIKeyModel.id == key_id)
    )
    api_key = result.scalar_one_or_none()
    
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found"
        )
    
    # Prevent deactivating own key
    if key_update.active is False and api_key.id == current_key.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot deactivate your own API key"
        )
    
    # Update fields
    if key_update.active is not None:
        api_key.active = key_update.active
    if key_update.description is not None:
        api_key.description = key_update.description
    
    await db.commit()
    await db.refresh(api_key)
    
    return APIKeyResponse.from_orm(api_key)

@app.delete("/auth/api-keys/{key_id}")
async def revoke_api_key(
    key_id: int,
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_permission("manage_api_keys"))
):
    """Revoke (deactivate) an API key (admin only)"""
    
    result = await db.execute(
        select(APIKeyModel).where(APIKeyModel.id == key_id)
    )
    api_key = result.scalar_one_or_none()
    
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found"
        )
    
    # Prevent revoking own key
    if api_key.id == current_key.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot revoke your own API key"
        )
    
    api_key.active = False
    await db.commit()
    
    return {"message": f"API key '{api_key.name}' has been revoked"}

# -----------------------------
# Protected Resource Examples
# -----------------------------
@app.get("/protected/admin-only")
async def admin_only_endpoint(current_key: APIKeyModel = Depends(require_admin)):
    """Example endpoint that requires admin role"""
    return {
        "message": "This is an admin-only endpoint",
        "accessed_by": current_key.name,
        "role": current_key.role
    }

@app.get("/protected/editor-or-admin")
async def editor_or_admin_endpoint(current_key: APIKeyModel = Depends(require_editor_or_admin)):
    """Example endpoint that requires editor or admin role"""
    return {
        "message": "This endpoint requires write permission (editor or admin)",
        "accessed_by": current_key.name,
        "role": current_key.role
    }

@app.get("/protected/any-authenticated")
async def any_authenticated_endpoint(current_key: APIKeyModel = Depends(require_any_auth)):
    """Example endpoint that requires any valid authentication"""
    return {
        "message": "This endpoint requires any valid API key",
        "accessed_by": current_key.name,
        "role": current_key.role
    }

# -----------------------------
# Health and System Endpoints
# -----------------------------
@app.get("/health")
async def health_check():
    """Public health check endpoint"""
    return {
        "status": "healthy",
        "service": "CNS Authentication API",
        "version": "1.0.0"
    }

@app.get("/system/stats")
async def system_stats(
    db: AsyncSession = Depends(get_db),
    current_key: APIKeyModel = Depends(require_admin)
):
    """System statistics (admin only)"""
    
    # Count API keys by role
    total_keys = await db.execute(select(func.count(APIKeyModel.id)))
    active_keys = await db.execute(
        select(func.count(APIKeyModel.id)).where(APIKeyModel.active == True)
    )
    
    # Count by role
    role_counts = {}
    for role in Role:
        count_result = await db.execute(
            select(func.count(APIKeyModel.id)).where(
                and_(APIKeyModel.role == role.value, APIKeyModel.active == True)
            )
        )
        role_counts[role.value] = count_result.scalar()
    
    return {
        "total_api_keys": total_keys.scalar(),
        "active_api_keys": active_keys.scalar(),
        "keys_by_role": role_counts,
        "available_roles": [role.value for role in Role],
        "permissions_by_role": {
            role.value: list(permissions) 
            for role, permissions in ROLE_PERMISSIONS.items()
        }
    }

# -----------------------------
# Example integration with CNS Admin API
# -----------------------------
@app.get("/cns/alerts")
async def list_cns_alerts(current_key: APIKeyModel = Depends(require_any_auth)):
    """Example CNS endpoint - list alerts (any authenticated user)"""
    return {
        "message": "CNS alerts would be listed here",
        "accessed_by": current_key.name,
        "permissions": list(ROLE_PERMISSIONS.get(Role(current_key.role), set()))
    }

@app.post("/cns/alerts")
async def create_cns_alert(current_key: APIKeyModel = Depends(require_editor_or_admin)):
    """Example CNS endpoint - create alert (editor or admin)"""
    return {
        "message": "CNS alert would be created here",
        "accessed_by": current_key.name,
        "role": current_key.role
    }

@app.delete("/cns/alerts/{alert_id}")
async def delete_cns_alert(
    alert_id: str,
    current_key: APIKeyModel = Depends(require_admin)
):
    """Example CNS endpoint - delete alert (admin only)"""
    return {
        "message": f"CNS alert {alert_id} would be deleted here",
        "accessed_by": current_key.name,
        "role": current_key.role
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8020)