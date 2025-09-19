"""
Enhanced Continuous Notification System - Single-file prototype
Features added / upgraded from previous prototype:
- Endpoints requested by user:
  - POST /alert/maritime         -> maritime-specific alert
  - POST /alert                 -> generic alert (backwards compatible)
  - GET  /health                -> health check
  - GET  /config                -> current config (no secrets)
  - GET  /                     -> service info & features
  - POST /test/maritime-alert   -> send a dev/test maritime alert
- Channel-specific templates (email/html, sms short, webhook payload)
- Severity mapping with configurable rules and label overrides
- Smart rate limiting using Redis (optional) + in-memory fallback
- Suppression windows per (source,metric,severity) with dedup keys
- Webhook retry with exponential backoff and jitter
- Delivery audit/logging (prints + optional file-based audit log)
- Pluggable delivery adapters (webhook, email via aiosmtplib, Twilio SMS)
- Template preview helper endpoints

Run:
  pip install fastapi uvicorn httpx jinja2 aiosmtplib redis python-dotenv
  (optional) pip install twilio
  uvicorn enhanced_notifications:app --reload

This is a prototype. Replace secrets and configure production components before using.
"""

from fastapi import FastAPI, BackgroundTasks, HTTPException, Body
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
import httpx
import asyncio
import time
import os
import json
from jinja2 import Template
import logging

# async email
try:
    import aiosmtplib
    AIOSMTP_AVAILABLE = True
except Exception:
    AIOSMTP_AVAILABLE = False

# optional redis
try:
    import redis.asyncio as aioredis
    REDIS_AVAILABLE = True
except Exception:
    aioredis = None
    REDIS_AVAILABLE = False

# optional twilio
try:
    from twilio.rest import Client as TwilioClient
    TWILIO_AVAILABLE = True
except Exception:
    TwilioClient = None
    TWILIO_AVAILABLE = False

app = FastAPI(title="Continuous Notification System - Enhanced")

# -----------------------------
# Basic logging / audit
# -----------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cns-enhanced")
AUDIT_PATH = os.getenv("AUDIT_LOG_PATH")  # example: /var/log/cns_audit.log

def audit_log(obj: dict):
    s = json.dumps(obj, default=str)
    logger.info(s)
    if AUDIT_PATH:
        try:
            with open(AUDIT_PATH, "a") as f:
                f.write(s + "\n")
        except Exception as e:
            logger.warning("Failed to write audit log: %s", e)

# -----------------------------
# Config (expose via /config but strip secrets)
# -----------------------------
CONFIG = {
    "service": "cns-enhanced",
    "version": "0.2",
    "features": [
        "multi-channel-webhook-email-sms",
        "redis-rate-limiting",
        "severity-classifier",
        "template-system",
        "webhook-retry-backoff",
    ],
    "defaults": {
        "suppression_window": 60,
        "max_per_window": 5,
    }
}

# env-driven secrets (not exposed in /config)
SMTP_HOST = os.getenv("SMTP_HOST", "localhost")
SMTP_PORT = int(os.getenv("SMTP_PORT", 25))
SMTP_USER = os.getenv("SMTP_USER")
SMTP_PASS = os.getenv("SMTP_PASS")
FROM_EMAIL = os.getenv("FROM_EMAIL", "alerts@example.com")

TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_TOKEN = os.getenv("TWILIO_TOKEN")
TWILIO_FROM = os.getenv("TWILIO_FROM")

REDIS_URL = os.getenv("REDIS_URL")

# -----------------------------
# Models
# -----------------------------
class Alert(BaseModel):
    id: Optional[str] = None
    source: str
    metric: str
    value: Any
    severity: Optional[str] = None
    details: Optional[Dict[str, Any]] = {}
    channels: Optional[List[str]] = ["webhook", "email"]
    template: Optional[Dict[str, str]] = None  # channel -> template string

class MaritimeAlert(Alert):
    vessel_id: Optional[str] = None
    location: Optional[Dict[str, float]] = None  # {lat: .., lon: ..}
    mmsi: Optional[str] = None

class DeliveryResult(BaseModel):
    channel: str
    success: bool
    info: Optional[str] = None

# -----------------------------
# Templates
# -----------------------------
DEFAULT_TEMPLATES = {
    "email": """
        <p><strong>Alert</strong> from {{source}}</p>
        <p>Metric: {{metric}}<br/>Value: {{value}}<br/>Severity: {{severity}}</p>
        <p>Details:</p>
        <ul>{% for k,v in details.items() %}<li>{{k}}: {{v}}</li>{% endfor %}</ul>
    """,
    "sms": "Alert {{source}}/{{metric}}={{value}} ({{severity}})",
    "webhook": "{\"source\":\"{{source}}\", \"metric\":\"{{metric}}\", \"value\":\"{{value}}\", \"severity\":\"{{severity}}\"}",
}

def render_template_for(channel: str, template_override: Optional[Dict[str,str]], context: dict) -> str:
    template_str = None
    if template_override and channel in template_override:
        template_str = template_override[channel]
    else:
        template_str = DEFAULT_TEMPLATES.get(channel)
    t = Template(template_str)
    return t.render(**context)

# -----------------------------
# Severity classification (configurable rules)
# -----------------------------
SEVERITY_RULES = [
    {"metric": "cpu", "thresholds": {"critical": 90, "high": 75, "medium": 50}},
    # add more metric-specific rules here
]


def classify_severity(alert: Alert) -> str:
    if alert.severity:
        s = alert.severity.lower()
        if s in ("low", "medium", "high", "critical"):
            return s
    try:
        v = float(alert.value)
        for r in SEVERITY_RULES:
            if r["metric"] in alert.metric.lower():
                th = r["thresholds"]
                if v >= th.get("critical", 999):
                    return "critical"
                if v >= th.get("high", 999):
                    return "high"
                if v >= th.get("medium", 999):
                    return "medium"
                return "low"
        # generic thresholds
        if v >= 90:
            return "critical"
        if v >= 75:
            return "high"
        if v >= 50:
            return "medium"
        return "low"
    except Exception:
        txt = f"{alert.metric} {alert.details}"
        if "error" in txt.lower() or "failed" in txt.lower():
            return "high"
        return "medium"

# -----------------------------
# Rate limiter implementation (Redis optional)
# -----------------------------
class RateLimiter:
    def __init__(self, redis_url: Optional[str] = None):
        self.redis_url = redis_url
        self.mem = {}
        self.lock = asyncio.Lock()
        self.redis = None

    async def init(self):
        if self.redis_url and REDIS_AVAILABLE:
            try:
                self.redis = aioredis.from_url(self.redis_url)
            except Exception as e:
                logger.warning("Redis init failed: %s", e)

    def _trim(self, lst, window):
        cutoff = time.time() - window
        return [t for t in lst if t >= cutoff]

    async def allow(self, key: str, window: int = 60, max_per_window: int = 5) -> bool:
        if self.redis:
            try:
                cnt = await self.redis.incr(key)
                if cnt == 1:
                    await self.redis.expire(key, window)
                return cnt <= max_per_window
            except Exception as e:
                logger.warning("Redis allow failed: %s", e)
        async with self.lock:
            lst = self.mem.get(key, [])
            lst = self._trim(lst, window)
            if len(lst) >= max_per_window:
                self.mem[key] = lst
                return False
            lst.append(time.time())
            self.mem[key] = lst
            return True

rate_limiter = RateLimiter(redis_url=REDIS_URL)

# -----------------------------
# Delivery manager: webhook retry/backoff, async email, sms
# -----------------------------
class DeliveryManager:
    def __init__(self):
        self.http = httpx.AsyncClient(timeout=5.0)
        self.twilio = None
        if TWILIO_AVAILABLE and TWILIO_SID and TWILIO_TOKEN:
            self.twilio = TwilioClient(TWILIO_SID, TWILIO_TOKEN)

    async def webhook_with_retry(self, url: str, payload: dict, attempts: int = 3) -> DeliveryResult:
        base = 0.5
        for i in range(attempts):
            try:
                r = await self.http.post(url, json=payload)
                if r.status_code < 400:
                    return DeliveryResult(channel="webhook", success=True, info=f"{r.status_code}")
                else:
                    info = f"{r.status_code}:{r.text}"
            except Exception as e:
                info = str(e)
            # backoff with jitter
            backoff = base * (2 ** i)
            backoff = backoff * (0.8 + 0.4 * (os.urandom(1)[0] / 255.0))
            await asyncio.sleep(backoff)
        return DeliveryResult(channel="webhook", success=False, info=info)

    async def send_email(self, to: str, subject: str, body: str) -> DeliveryResult:
        if not AIOSMTP_AVAILABLE:
            return DeliveryResult(channel="email", success=False, info="aiosmtplib not installed")
        try:
            message = {
                "From": FROM_EMAIL,
                "To": to,
                "Subject": subject,
                "Content-Type": "text/html",
                "Body": body,
            }
            await aiosmtplib.send(
                body=body,
                hostname=SMTP_HOST,
                port=SMTP_PORT,
                username=SMTP_USER,
                password=SMTP_PASS,
                start_tls=True if SMTP_USER and SMTP_PASS else False,
                sender=FROM_EMAIL,
                recipients=[to],
            )
            return DeliveryResult(channel="email", success=True)
        except Exception as e:
            return DeliveryResult(channel="email", success=False, info=str(e))

    async def send_sms(self, to: str, body: str) -> DeliveryResult:
        if not self.twilio or not TWILIO_FROM:
            return DeliveryResult(channel="sms", success=False, info="twilio not configured")
        try:
            msg = self.twilio.messages.create(body=body, from_=TWILIO_FROM, to=to)
            return DeliveryResult(channel="sms", success=True, info=msg.sid)
        except Exception as e:
            return DeliveryResult(channel="sms", success=False, info=str(e))

    async def notify(self, alert: Alert, rendered_by_channel: Dict[str, str], recipients: Dict[str, List[str]]) -> List[DeliveryResult]:
        tasks = []
        if "webhook" in alert.channels and recipients.get("webhook_urls"):
            for url in recipients["webhook_urls"]:
                payload = {
                    "alert": rendered_by_channel.get("webhook"),
                    "meta": alert.dict()
                }
                tasks.append(self.webhook_with_retry(url, payload))
        if "email" in alert.channels and recipients.get("emails"):
            for to in recipients["emails"]:
                tasks.append(self.send_email(to, f"Alert: {alert.metric} [{alert.source}]", rendered_by_channel.get("email")))
        if "sms" in alert.channels and recipients.get("phones"):
            for phone in recipients["phones"]:
                tasks.append(self.send_sms(phone, rendered_by_channel.get("sms")))
        results = []
        if tasks:
            done = await asyncio.gather(*tasks, return_exceptions=True)
            for d in done:
                if isinstance(d, DeliveryResult):
                    results.append(d)
                else:
                    results.append(DeliveryResult(channel="unknown", success=False, info=str(d)))
        return results

delivery = DeliveryManager()

# -----------------------------
# Example recipients config
# -----------------------------
RECIPIENTS = {
    "webhook_urls": [os.getenv("EXAMPLE_WEBHOOK")] if os.getenv("EXAMPLE_WEBHOOK") else [],
    "emails": [os.getenv("EXAMPLE_EMAIL") or "oncall@example.com"],
    "phones": [os.getenv("EXAMPLE_PHONE")] if os.getenv("EXAMPLE_PHONE") else [],
}

# -----------------------------
# Startup
# -----------------------------
@app.on_event("startup")
async def startup():
    await rate_limiter.init()

# -----------------------------
# Helper: build suppression key
# -----------------------------
def suppression_key_for(alert: Alert) -> str:
    base = f"cns:{alert.source}:{alert.metric}:{alert.severity}"
    if getattr(alert, "vessel_id", None):
        base += f":{getattr(alert, 'vessel_id')}"
    return base

# -----------------------------
# Endpoint implementations
# -----------------------------
@app.get("/health")
async def health():
    # simple health: service up + redis ping
    redis_ok = False
    if rate_limiter.redis:
        try:
            await rate_limiter.redis.ping()
            redis_ok = True
        except Exception:
            redis_ok = False
    return {"ok": True, "redis": redis_ok}

@app.get("/config")
async def get_config():
    # return CONFIG but hide secrets
    out = CONFIG.copy()
    out["defaults"] = CONFIG["defaults"]
    out["recipients_preview"] = {k: (v[:1] if v else []) for k, v in RECIPIENTS.items()}
    return out

@app.get("/")
async def root():
    return {"service": CONFIG["service"], "version": CONFIG["version"], "features": CONFIG["features"]}

@app.post("/alert")
async def post_alert(alert: Alert, background_tasks: BackgroundTasks):
    # backwards-compatible generic alert
    return await _process_alert(alert, background_tasks)

@app.post("/alert/maritime")
async def post_maritime_alert(alert: MaritimeAlert = Body(...), background_tasks: BackgroundTasks = None):
    # maritime-specific handling: enrich with vessel info (placeholder)
    if not alert.severity:
        alert.severity = classify_severity(alert)
    # add enrichment example
    if alert.mmsi and not alert.vessel_id:
        alert.vessel_id = f"vessel-{alert.mmsi}"
    return await _process_alert(alert, background_tasks)

@app.post("/test/maritime-alert")
async def test_maritime_alert(background_tasks: BackgroundTasks):
    a = MaritimeAlert(
        id="test-1",
        source="test-sensor",
        metric="suspicious-approach",
        value=1,
        details={"note": "Unit test maritime alert"},
        channels=["webhook", "email", "sms"],
        vessel_id="TESTVSL",
        location={"lat": 12.34, "lon": 56.78}
    )
    return await _process_alert(a, background_tasks, test_mode=True)

# template preview endpoint
@app.post("/template/preview")
async def template_preview(template: Dict[str, str], alert: Alert = Body(...)):
    ctx = {"source": alert.source, "metric": alert.metric, "value": alert.value, "severity": alert.severity or classify_severity(alert), "details": alert.details}
    out = {c: render_template_for(c, template, ctx) for c in template.keys()}
    return out

# -----------------------------
# Core processing logic
# -----------------------------
async def _process_alert(alert: Alert, background_tasks: BackgroundTasks, test_mode: bool = False):
    # classify severity
    alert.severity = classify_severity(alert)

    # suppression key & rate limit
    key = suppression_key_for(alert)
    allowed = await rate_limiter.allow(key, window=CONFIG["defaults"]["suppression_window"], max_per_window=CONFIG["defaults"]["max_per_window"])
    if not allowed and not test_mode:
        audit_log({"event": "suppressed", "key": key, "alert": alert.dict()})
        raise HTTPException(status_code=429, detail="Alert suppressed due to rate limiting")

    # render templates per channel
    ctx = {"source": alert.source, "metric": alert.metric, "value": alert.value, "severity": alert.severity, "details": alert.details or {}}
    rendered = {ch: render_template_for(ch, alert.template, ctx) for ch in alert.channels}

    # send in background
    if background_tasks:
        background_tasks.add_task(_send_and_record, alert, rendered)
    else:
        # if no background tasks provided, send inline (useful for test endpoints)
        await _send_and_record(alert, rendered)

    audit_log({"event": "accepted", "alert": alert.dict()})
    return {"status": "accepted", "severity": alert.severity}

async def _send_and_record(alert: Alert, rendered: Dict[str, str]):
    results = await delivery.notify(alert, rendered, RECIPIENTS)
    rec = {"alert_id": alert.id, "results": [r.dict() for r in results], "alert": alert.dict(), "ts": time.time()}
    audit_log({"event": "delivered", **rec})

# -----------------------------
# If run directly
# -----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("enhanced_notifications:app", host="0.0.0.0", port=8000, reload=True)

# -----------------------------
# Next-level ideas (future)
# - Web UI for template + recipient management
# - Admin API (auth) to change suppression windows per-source
# - Graphs/metrics for delivery success rates
# - Policy engine for severity based on ML models
# - Support other channels (Slack, MS Teams, PagerDuty)
# -----------------------------

