import os
import io
import csv
import re
import math
import json
import base64
import hmac
import hashlib
import secrets
import time
from pathlib import Path
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Depends, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File, Form, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import create_engine, Column, Integer, Float, String, ForeignKey, DateTime, Text, Boolean, func
from sqlalchemy.orm import DeclarativeBase, sessionmaker, Session, relationship
from pydantic import BaseModel
from datetime import datetime, timedelta
from typing import Optional
import uvicorn

load_dotenv()

SQLALCHEMY_DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./ps54.db")
connect_args = {"check_same_thread": False} if SQLALCHEMY_DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

JWT_SECRET = os.getenv("JWT_SECRET", "ps54-super-secret-key-change-me")
JWT_EXPIRE_HOURS = 24

class Base(DeclarativeBase):
    pass

# ---------- TABLES ----------
class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, nullable=False, index=True)
    hashed_password = Column(String, nullable=False)
    full_name = Column(String, nullable=True)
    role = Column(String, default="citizen")  # admin, driver, citizen
    created_at = Column(DateTime, default=datetime.utcnow)

class Bin(Base):
    __tablename__ = "bins"
    id = Column(Integer, primary_key=True, index=True)
    location = Column(String, nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    fill_level = Column(Integer, default=0)
    status = Column(String, default="active")
    overflow_probability = Column(Float, nullable=True)
    priority_score = Column(Float, nullable=True)
    priority_level = Column(String, nullable=True)
    readings = relationship("SensorReading", back_populates="bin")

class SensorReading(Base):
    __tablename__ = "sensor_readings"
    id = Column(Integer, primary_key=True, index=True)
    bin_id = Column(Integer, ForeignKey("bins.id"), nullable=False)
    fill_level = Column(Integer, nullable=False)
    weight_kg = Column(Float, nullable=True)
    recorded_at = Column(DateTime, default=datetime.utcnow)
    bin = relationship("Bin", back_populates="readings")

class Complaint(Base):
    __tablename__ = "complaints"
    id = Column(Integer, primary_key=True, index=True)
    citizen_name = Column(String, default="Citizen")
    category = Column(String, default="overflow")
    description = Column(Text, nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    image_url = Column(String, nullable=True)
    status = Column(String, default="pending")
    created_at = Column(DateTime, default=datetime.utcnow)
    area_verified = Column(Boolean, default=False)
    metadata_verified = Column(Boolean, default=False)
    verification_score = Column(Float, nullable=True)
    nearest_bin_id = Column(Integer, nullable=True)
    nearest_bin_distance_km = Column(Float, nullable=True)
    exif_latitude = Column(Float, nullable=True)
    exif_longitude = Column(Float, nullable=True)
    gps_match_distance_km = Column(Float, nullable=True)
    photo_taken_at = Column(String, nullable=True)
    verification_note = Column(String, nullable=True)

class Vehicle(Base):
    __tablename__ = "vehicles"
    id = Column(Integer, primary_key=True, index=True)
    registration_number = Column(String, unique=True, nullable=False)
    driver_name = Column(String, nullable=True)
    capacity_kg = Column(Float, default=1000.0)
    current_load_kg = Column(Float, default=0.0)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    status = Column(String, default="available")
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

class CollectionRecord(Base):
    __tablename__ = "collection_records"
    id = Column(Integer, primary_key=True, index=True)
    bin_id = Column(Integer, ForeignKey("bins.id"), nullable=False)
    vehicle_id = Column(Integer, ForeignKey("vehicles.id"), nullable=True)
    waste_collected_kg = Column(Float, default=0.0)
    distance_km = Column(Float, default=0.0)
    collected_at = Column(DateTime, default=datetime.utcnow)

class WardPrediction(Base):
    __tablename__ = "ward_predictions"
    id = Column(Integer, primary_key=True, index=True)
    ward_id = Column(Integer, nullable=False)
    ward_name = Column(String, nullable=True)
    forecast_date = Column(String, nullable=False)
    predicted_waste_kg = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

class ImageDetection(Base):
    __tablename__ = "image_detections"
    id = Column(Integer, primary_key=True, index=True)
    complaint_id = Column(Integer, nullable=True)
    class_name = Column(String, nullable=False)
    confidence = Column(Float, nullable=True)
    bbox_json = Column(Text, nullable=True)
    image_url = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)

# ---------- AUTH HELPERS (No extra packages needed) ----------
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return f"{salt}${dk.hex()}"

def verify_password(password: str, stored: str) -> bool:
    try:
        salt, hex_hash = stored.split("$", 1)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
        return hmac.compare_digest(dk.hex(), hex_hash)
    except Exception:
        return False

def b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("utf-8")

def b64url_decode(data: str) -> bytes:
    pad = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + pad)

def create_access_token(user_id: int, role: str, email: str) -> str:
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user_id,
        "role": role,
        "email": email,
        "exp": int(time.time()) + JWT_EXPIRE_HOURS * 3600
    }
    h_b64 = b64url_encode(json.dumps(header, separators=(",", ":")).encode())
    p_b64 = b64url_encode(json.dumps(payload, separators=(",", ":")).encode())
    signing_input = f"{h_b64}.{p_b64}".encode()
    sig = hmac.new(JWT_SECRET.encode(), signing_input, hashlib.sha256).digest()
    return f"{h_b64}.{p_b64}.{b64url_encode(sig)}"

def decode_access_token(token: str) -> dict:
    try:
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("Invalid token")
        h_b64, p_b64, s_b64 = parts
        signing_input = f"{h_b64}.{p_b64}".encode()
        expected_sig = hmac.new(JWT_SECRET.encode(), signing_input, hashlib.sha256).digest()
        actual_sig = b64url_decode(s_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            raise ValueError("Invalid signature")
        payload = json.loads(b64url_decode(p_b64).decode())
        if payload.get("exp", 0) < int(time.time()):
            raise ValueError("Token expired")
        return payload
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

# ---------- SCHEMAS ----------
class UserRegister(BaseModel):
    email: str
    password: str
    full_name: Optional[str] = None
    role: str = "citizen"  # citizen, driver, admin

class UserLogin(BaseModel):
    email: str
    password: str

class UserOut(BaseModel):
    id: int
    email: str
    full_name: Optional[str]
    role: str
    created_at: datetime
    model_config = {"from_attributes": True}

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    user_id: int
    full_name: Optional[str] = None

class BinCreate(BaseModel):
    location: str
    latitude: float
    longitude: float
    fill_level: int = 0
    status: str = "active"

class BinOut(BaseModel):
    id: int
    location: str
    latitude: float
    longitude: float
    fill_level: int
    status: str
    overflow_probability: Optional[float] = None
    priority_score: Optional[float] = None
    priority_level: Optional[str] = None
    model_config = {"from_attributes": True}

class FillUpdate(BaseModel):
    fill_level: int

class ReadingCreate(BaseModel):
    fill_level: int
    weight_kg: Optional[float] = None

class ReadingOut(BaseModel):
    id: int
    bin_id: int
    fill_level: int
    weight_kg: Optional[float]
    recorded_at: datetime
    model_config = {"from_attributes": True}

class ComplaintCreate(BaseModel):
    citizen_name: str = "Citizen"
    category: str = "overflow"
    description: str
    latitude: float
    longitude: float
    image_url: Optional[str] = None

class ComplaintStatusUpdate(BaseModel):
    status: str

class ComplaintOut(BaseModel):
    id: int
    citizen_name: str
    category: str
    description: str
    latitude: float
    longitude: float
    image_url: Optional[str] = None
    status: str
    created_at: datetime
    area_verified: Optional[bool] = False
    metadata_verified: Optional[bool] = False
    verification_score: Optional[float] = None
    nearest_bin_id: Optional[int] = None
    nearest_bin_distance_km: Optional[float] = None
    exif_latitude: Optional[float] = None
    exif_longitude: Optional[float] = None
    gps_match_distance_km: Optional[float] = None
    photo_taken_at: Optional[str] = None
    verification_note: Optional[str] = None
    model_config = {"from_attributes": True}

class PhotoMetadataCheckOut(BaseModel):
    exif_latitude: Optional[float] = None
    exif_longitude: Optional[float] = None
    photo_taken_at: Optional[str] = None
    has_gps_metadata: bool
    gps_match_distance_km: Optional[float] = None
    metadata_verified: bool
    area_verified: bool
    verification_score: float
    nearest_bin_id: Optional[int] = None
    nearest_bin_distance_km: Optional[float] = None
    verification_note: str

class VehicleCreate(BaseModel):
    registration_number: str
    driver_name: Optional[str] = None
    capacity_kg: float = 1000.0
    status: str = "available"

class VehicleLocationUpdate(BaseModel):
    latitude: float
    longitude: float
    current_load_kg: Optional[float] = None
    status: Optional[str] = None

class VehicleStatusUpdate(BaseModel):
    status: str
    current_load_kg: Optional[float] = None

class VehicleOut(BaseModel):
    id: int
    registration_number: str
    driver_name: Optional[str]
    capacity_kg: float
    current_load_kg: float
    latitude: Optional[float]
    longitude: Optional[float]
    status: str
    updated_at: datetime
    model_config = {"from_attributes": True}

class CollectionCreate(BaseModel):
    bin_id: int
    vehicle_id: Optional[int] = None
    waste_collected_kg: float = 0.0
    distance_km: float = 0.0

class CollectionOut(CollectionCreate):
    id: int
    collected_at: datetime
    model_config = {"from_attributes": True}

class DashboardKPIs(BaseModel):
    total_bins: int
    critical_bins: int
    total_vehicles: int
    active_vehicles: int
    total_complaints: int
    pending_complaints: int
    total_waste_recorded_kg: float

class WeatherResponse(BaseModel):
    latitude: float
    longitude: float
    temperature_c: Optional[float]
    rainfall_mm: Optional[float]
    rain_mm: Optional[float]
    weather_code: Optional[int]
    condition: str
    flood_alert: bool

class FuelAnalytics(BaseModel):
    total_collections: int
    total_distance_km: float
    total_waste_collected_kg: float
    estimated_fuel_liters: float
    estimated_fuel_cost_inr: float
    estimated_co2_kg: float

class WardPredictionOut(BaseModel):
    id: int
    ward_id: int
    ward_name: Optional[str]
    forecast_date: str
    predicted_waste_kg: float
    created_at: datetime
    model_config = {"from_attributes": True}

class DaysToFullOut(BaseModel):
    bin_id: int
    location: str
    current_fill_level: int
    remaining_fill_percent: float
    estimated_daily_fill_percent: float
    estimated_days_to_full: float
    estimated_hours_to_full: float
    method: str
    used_iot_sensor: bool
    notes: str

# ---------- WEBSOCKET MANAGER ----------
class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in list(self.active_connections):
            try:
                await connection.send_json(message)
            except Exception:
                self.disconnect(connection)

manager = ConnectionManager()

app = FastAPI()

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def get_current_user(authorization: Optional[str] = Header(None), db: Session = Depends(get_db)) -> User:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization.split(" ", 1)[1].strip()
    payload = decode_access_token(token)
    user_id = payload.get("sub")
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user

def require_role(*roles: str):
    def checker(user: User = Depends(get_current_user)) -> User:
        if user.role not in roles:
            raise HTTPException(status_code=403, detail=f"Requires role: {', '.join(roles)}")
        return user
    return checker

# ---------- HELPERS ----------
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))

def extract_exif_metadata(file_bytes: bytes):
    exif_lat = None
    exif_lon = None
    photo_taken_at = None
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(file_bytes))
        exif = img.getexif()
        if exif:
            gps_info = exif.get_ifd(0x8825)
            if gps_info:
                def to_deg(vals):
                    d, m, s = [float(v) for v in vals]
                    return d + (m / 60.0) + (s / 3600.0)
                lat_vals = gps_info.get(2)
                lat_ref = gps_info.get(1)
                lon_vals = gps_info.get(4)
                lon_ref = gps_info.get(3)
                if lat_vals and lon_vals:
                    lat = to_deg(lat_vals)
                    lon = to_deg(lon_vals)
                    if lat_ref in ("S", "s"):
                        lat = -lat
                    if lon_ref in ("W", "w"):
                        lon = -lon
                    exif_lat = round(lat, 6)
                    exif_lon = round(lon, 6)
            exif_ifd = exif.get_ifd(0x8769)
            if exif_ifd and 36867 in exif_ifd:
                photo_taken_at = str(exif_ifd.get(36867))
            elif exif.get(36867):
                photo_taken_at = str(exif.get(36867))
    except Exception:
        pass
    return exif_lat, exif_lon, photo_taken_at

def verify_area_logic(db, clicked_lat, clicked_lon, exif_lat=None, exif_lon=None, photo_taken_at=None):
    notes = []
    score = 0.0
    metadata_verified = False

    if exif_lat is None or exif_lon is None:
        return {
            "metadata_verified": False,
            "area_verified": False,
            "verification_score": 0.0,
            "nearest_bin_id": None,
            "nearest_bin_distance_km": None,
            "gps_match_distance_km": None,
            "note": "REJECTED: Photo has no EXIF GPS metadata.",
        }

    exif_in_bounds = (18.80 <= exif_lat <= 19.35) and (72.70 <= exif_lon <= 73.10)
    if exif_in_bounds:
        score += 35
        notes.append("EXIF GPS within municipal region")
    else:
        notes.append("EXIF GPS outside municipal bounds")

    gps_diff_km = haversine_km(clicked_lat, clicked_lon, exif_lat, exif_lon)
    if gps_diff_km <= 0.2:
        score += 30
        metadata_verified = True
        notes.append(f"EXIF GPS matches clicked GPS ({gps_diff_km:.3f} km)")
    else:
        notes.append(f"EXIF GPS does NOT match clicked GPS (diff {gps_diff_km:.2f} km)")

    bins = db.query(Bin).all()
    nearest_bin = None
    nearest_dist = None
    if bins:
        for b in bins:
            d = haversine_km(exif_lat, exif_lon, b.latitude, b.longitude)
            if nearest_dist is None or d < nearest_dist:
                nearest_dist = d
                nearest_bin = b
        if nearest_dist <= 0.5:
            score += 20
            notes.append(f"Near known bin #{nearest_bin.id} ({nearest_dist:.3f} km)")
        elif nearest_dist <= 2.0:
            score += 10
            notes.append(f"Moderately near bin #{nearest_bin.id} ({nearest_dist:.3f} km)")
        else:
            notes.append(f"Far from known bins ({nearest_dist:.2f} km)")

    cutoff = datetime.utcnow() - timedelta(hours=24)
    recent = db.query(Complaint).filter(Complaint.created_at >= cutoff).all()
    dup_found = any(haversine_km(exif_lat, exif_lon, c.latitude, c.longitude) <= 0.1 for c in recent)
    if dup_found:
        notes.append("Duplicate complaint already exists nearby in last 24h")
    else:
        score += 15
        notes.append("No nearby duplicate complaint")

    if photo_taken_at:
        score += 5
        notes.append(f"Photo timestamp present: {photo_taken_at}")
    else:
        notes.append("No DateTimeOriginal timestamp in EXIF")

    area_verified = bool(exif_in_bounds and metadata_verified and score >= 60.0)
    return {
        "metadata_verified": metadata_verified,
        "area_verified": area_verified,
        "verification_score": round(min(score, 100.0), 2),
        "nearest_bin_id": nearest_bin.id if nearest_bin else None,
        "nearest_bin_distance_km": round(nearest_dist, 3) if nearest_dist is not None else None,
        "gps_match_distance_km": round(gps_diff_km, 3),
        "note": "; ".join(notes),
    }

def compute_days_to_full(db, bin_obj):
    fill = max(0, min(100, int(bin_obj.fill_level or 0)))
    remaining = max(0.0, 100.0 - float(fill))
    if remaining == 0:
        return DaysToFullOut(
            bin_id=bin_obj.id, location=bin_obj.location, current_fill_level=fill,
            remaining_fill_percent=0.0, estimated_daily_fill_percent=0.0,
            estimated_days_to_full=0.0, estimated_hours_to_full=0.0,
            method="already_full", used_iot_sensor=False, notes="Bin is already full"
        )
    readings = db.query(SensorReading).filter(SensorReading.bin_id == bin_obj.id).order_by(SensorReading.recorded_at.asc()).all()
    if len(readings) >= 2:
        first, last = readings[0], readings[-1]
        dt_days = (last.recorded_at - first.recorded_at).total_seconds() / 86400.0
        if dt_days > 0.001:
            rate = (float(last.fill_level) - float(first.fill_level)) / dt_days
            if rate > 0:
                days = remaining / rate
                return DaysToFullOut(
                    bin_id=bin_obj.id, location=bin_obj.location, current_fill_level=fill,
                    remaining_fill_percent=round(remaining, 2), estimated_daily_fill_percent=round(rate, 2),
                    estimated_days_to_full=round(days, 2), estimated_hours_to_full=round(days * 24.0, 1),
                    method="iot_sensor_trend", used_iot_sensor=True,
                    notes="Calculated from recent sensor reading trend"
                )
    total_bins = db.query(func.count(Bin.id)).scalar() or 1
    wards = db.query(WardPrediction).all()
    daily_rate = 15.0
    note = "Estimated using default prototype fill rate"
    if wards:
        avg_waste = sum(w.predicted_waste_kg for w in wards) / len(wards)
        per_bin_kg = avg_waste / max(total_bins, 1)
        daily_rate = max(5.0, min(per_bin_kg, 50.0))
        note = f"Estimated from ward waste forecast average across {total_bins} bins"
    if bin_obj.overflow_probability is not None:
        p = float(bin_obj.overflow_probability)
        if p > 1.0:
            p /= 100.0
        p = max(0.0, min(1.0, p))
        daily_rate = daily_rate * (0.8 + 0.4 * p)
        note += f"; adjusted by overflow_probability={round(p,2)}"
    days = remaining / max(daily_rate, 1.0)
    return DaysToFullOut(
        bin_id=bin_obj.id, location=bin_obj.location, current_fill_level=fill,
        remaining_fill_percent=round(remaining, 2), estimated_daily_fill_percent=round(daily_rate, 2),
        estimated_days_to_full=round(days, 2), estimated_hours_to_full=round(days * 24.0, 1),
        method="rule_based_ward_forecast", used_iot_sensor=False, notes=note
    )

# ---------- ROUTES ----------
@app.get("/")
def home():
    return {"message": "Backend is working"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)

# ---------- AUTH ROUTES ----------
@app.post("/auth/register", response_model=UserOut)
def register(user: UserRegister, db: Session = Depends(get_db)):
    email = user.email.strip().lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=400, detail="Email already registered")
    role = (user.role or "citizen").strip().lower()
    if role not in ("admin", "driver", "citizen"):
        raise HTTPException(status_code=400, detail="Role must be admin, driver, or citizen")
    db_user = User(
        email=email,
        hashed_password=hash_password(user.password),
        full_name=user.full_name,
        role=role,
    )
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user

@app.post("/auth/login", response_model=TokenResponse)
def login(credentials: UserLogin, db: Session = Depends(get_db)):
    email = credentials.email.strip().lower()
    db_user = db.query(User).filter(User.email == email).first()
    if not db_user or not verify_password(credentials.password, db_user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = create_access_token(db_user.id, db_user.role, db_user.email)
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        role=db_user.role,
        user_id=db_user.id,
        full_name=db_user.full_name,
    )

@app.get("/auth/me", response_model=UserOut)
def me(current_user: User = Depends(get_current_user)):
    return current_user

@app.get("/auth/users", response_model=list[UserOut])
def list_users(db: Session = Depends(get_db)):
    return db.query(User).all()

# ---------- BINS & SENSORS ----------
@app.get("/bins", response_model=list[BinOut])
def get_bins(db: Session = Depends(get_db)):
    return db.query(Bin).all()

@app.get("/bins/{bin_id}", response_model=BinOut)
def get_bin(bin_id: int, db: Session = Depends(get_db)):
    db_bin = db.query(Bin).filter(Bin.id == bin_id).first()
    if not db_bin:
        raise HTTPException(status_code=404, detail="Bin not found")
    return db_bin

@app.post("/bins", response_model=BinOut)
def add_bin(new_bin: BinCreate, db: Session = Depends(get_db)):
    db_bin = Bin(**new_bin.model_dump())
    db.add(db_bin)
    db.commit()
    db.refresh(db_bin)
    return db_bin

@app.patch("/bins/{bin_id}", response_model=BinOut)
def update_fill_level(bin_id: int, update: FillUpdate, db: Session = Depends(get_db)):
    db_bin = db.query(Bin).filter(Bin.id == bin_id).first()
    if not db_bin:
        raise HTTPException(status_code=404, detail="Bin not found")
    db_bin.fill_level = update.fill_level
    db.commit()
    db.refresh(db_bin)
    return db_bin

@app.post("/bins/{bin_id}/readings", response_model=ReadingOut)
async def add_reading(bin_id: int, reading: ReadingCreate, db: Session = Depends(get_db)):
    db_bin = db.query(Bin).filter(Bin.id == bin_id).first()
    if not db_bin:
        raise HTTPException(status_code=404, detail="Bin not found")
    new_reading = SensorReading(
        bin_id=bin_id,
        fill_level=reading.fill_level,
        weight_kg=reading.weight_kg
    )
    db.add(new_reading)
    db_bin.fill_level = reading.fill_level
    db.commit()
    db.refresh(new_reading)
    await manager.broadcast({
        "type": "bin_update",
        "bin_id": bin_id,
        "fill_level": reading.fill_level
    })
    return new_reading

@app.get("/bins/{bin_id}/readings", response_model=list[ReadingOut])
def get_readings(bin_id: int, db: Session = Depends(get_db)):
    return db.query(SensorReading).filter(SensorReading.bin_id == bin_id).all()

# ---------- COMPLAINTS ----------
@app.post("/complaints/check-photo-metadata", response_model=PhotoMetadataCheckOut)
async def check_photo_metadata(
    file: UploadFile = File(...),
    latitude: float = Form(19.076),
    longitude: float = Form(72.8777),
    db: Session = Depends(get_db)
):
    content = await file.read()
    exif_lat, exif_lon, taken_at = extract_exif_metadata(content)
    ver = verify_area_logic(db, latitude, longitude, exif_lat, exif_lon, taken_at)
    return PhotoMetadataCheckOut(
        exif_latitude=exif_lat,
        exif_longitude=exif_lon,
        photo_taken_at=taken_at,
        has_gps_metadata=bool(exif_lat is not None and exif_lon is not None),
        gps_match_distance_km=ver["gps_match_distance_km"],
        metadata_verified=ver["metadata_verified"],
        area_verified=ver["area_verified"],
        verification_score=ver["verification_score"],
        nearest_bin_id=ver["nearest_bin_id"],
        nearest_bin_distance_km=ver["nearest_bin_distance_km"],
        verification_note=ver["note"],
    )

@app.post("/complaints", response_model=ComplaintOut)
async def create_complaint(complaint: ComplaintCreate, db: Session = Depends(get_db)):
    db_complaint = Complaint(
        **complaint.model_dump(),
        area_verified=False,
        metadata_verified=False,
        verification_score=0.0,
        verification_note="No photo uploaded; metadata location verification not performed",
    )
    db.add(db_complaint)
    db.commit()
    db.refresh(db_complaint)
    await manager.broadcast({
        "type": "new_complaint",
        "complaint_id": db_complaint.id,
        "category": db_complaint.category,
        "area_verified": db_complaint.area_verified
    })
    return db_complaint

@app.post("/complaints/with-image", response_model=ComplaintOut)
async def create_complaint_with_image(
    citizen_name: str = Form("Citizen"),
    category: str = Form("overflow"),
    description: str = Form(...),
    latitude: float = Form(...),
    longitude: float = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    content = await file.read()
    exif_lat, exif_lon, taken_at = extract_exif_metadata(content)
    ver = verify_area_logic(db, latitude, longitude, exif_lat, exif_lon, taken_at)

    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", file.filename or "upload.jpg")
    saved_path = UPLOAD_DIR / f"{int(datetime.utcnow().timestamp())}_{safe_name}"
    saved_path.write_bytes(content)

    db_complaint = Complaint(
        citizen_name=citizen_name,
        category=category,
        description=description,
        latitude=latitude,
        longitude=longitude,
        image_url=f"/uploads/{saved_path.name}",
        status="pending",
        area_verified=ver["area_verified"],
        metadata_verified=ver["metadata_verified"],
        verification_score=ver["verification_score"],
        nearest_bin_id=ver["nearest_bin_id"],
        nearest_bin_distance_km=ver["nearest_bin_distance_km"],
        exif_latitude=exif_lat,
        exif_longitude=exif_lon,
        gps_match_distance_km=ver["gps_match_distance_km"],
        photo_taken_at=taken_at,
        verification_note=ver["note"],
    )
    db.add(db_complaint)
    db.commit()
    db.refresh(db_complaint)
    await manager.broadcast({
        "type": "new_complaint",
        "complaint_id": db_complaint.id,
        "category": db_complaint.category,
        "area_verified": db_complaint.area_verified
    })
    return db_complaint

@app.get("/complaints", response_model=list[ComplaintOut])
def get_complaints(status: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(Complaint)
    if status:
        query = query.filter(Complaint.status == status)
    return query.all()

@app.patch("/complaints/{complaint_id}/status", response_model=ComplaintOut)
def update_complaint_status(complaint_id: int, update: ComplaintStatusUpdate, db: Session = Depends(get_db)):
    db_complaint = db.query(Complaint).filter(Complaint.id == complaint_id).first()
    if not db_complaint:
        raise HTTPException(status_code=404, detail="Complaint not found")
    db_complaint.status = update.status
    db.commit()
    db.refresh(db_complaint)
    return db_complaint

# ---------- VEHICLES ----------
@app.post("/vehicles", response_model=VehicleOut)
def add_vehicle(vehicle: VehicleCreate, db: Session = Depends(get_db)):
    db_vehicle = Vehicle(**vehicle.model_dump())
    db.add(db_vehicle)
    db.commit()
    db.refresh(db_vehicle)
    return db_vehicle

@app.get("/vehicles", response_model=list[VehicleOut])
def get_vehicles(status: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(Vehicle)
    if status:
        query = query.filter(Vehicle.status == status)
    return query.all()

@app.patch("/vehicles/{vehicle_id}/location", response_model=VehicleOut)
async def update_vehicle_location(vehicle_id: int, loc: VehicleLocationUpdate, db: Session = Depends(get_db)):
    db_vehicle = db.query(Vehicle).filter(Vehicle.id == vehicle_id).first()
    if not db_vehicle:
        raise HTTPException(status_code=404, detail="Vehicle not found")
    db_vehicle.latitude = loc.latitude
    db_vehicle.longitude = loc.longitude
    if loc.current_load_kg is not None:
        db_vehicle.current_load_kg = loc.current_load_kg
    if loc.status is not None:
        db_vehicle.status = loc.status
    db.commit()
    db.refresh(db_vehicle)
    await manager.broadcast({
        "type": "vehicle_location",
        "vehicle_id": vehicle_id,
        "latitude": loc.latitude,
        "longitude": loc.longitude,
        "status": db_vehicle.status
    })
    return db_vehicle

@app.patch("/vehicles/{vehicle_id}/status", response_model=VehicleOut)
def update_vehicle_status(vehicle_id: int, update: VehicleStatusUpdate, db: Session = Depends(get_db)):
    db_vehicle = db.query(Vehicle).filter(Vehicle.id == vehicle_id).first()
    if not db_vehicle:
        raise HTTPException(status_code=404, detail="Vehicle not found")
    db_vehicle.status = update.status
    if update.current_load_kg is not None:
        db_vehicle.current_load_kg = update.current_load_kg
    db.commit()
    db.refresh(db_vehicle)
    return db_vehicle

# ---------- COLLECTIONS & ANALYTICS ----------
@app.post("/collections", response_model=CollectionOut)
async def add_collection(record: CollectionCreate, db: Session = Depends(get_db)):
    db_bin = db.query(Bin).filter(Bin.id == record.bin_id).first()
    if not db_bin:
        raise HTTPException(status_code=404, detail="Bin not found")
    new_record = CollectionRecord(**record.model_dump())
    db.add(new_record)
    db_bin.fill_level = 0
    db.commit()
    db.refresh(new_record)
    await manager.broadcast({
        "type": "bin_collected",
        "bin_id": record.bin_id,
        "waste_collected_kg": record.waste_collected_kg
    })
    return new_record

@app.get("/collections", response_model=list[CollectionOut])
def get_collections(db: Session = Depends(get_db)):
    return db.query(CollectionRecord).all()

@app.get("/analytics/fuel", response_model=FuelAnalytics)
def get_fuel_analytics(db: Session = Depends(get_db)):
    total_collections = db.query(func.count(CollectionRecord.id)).scalar() or 0
    total_distance = db.query(func.coalesce(func.sum(CollectionRecord.distance_km), 0.0)).scalar() or 0.0
    total_waste = db.query(func.coalesce(func.sum(CollectionRecord.waste_collected_kg), 0.0)).scalar() or 0.0
    fuel_liters = total_distance * 0.25
    fuel_cost = fuel_liters * 90.0
    co2_kg = fuel_liters * 2.68
    return FuelAnalytics(
        total_collections=total_collections,
        total_distance_km=float(total_distance),
        total_waste_collected_kg=float(total_waste),
        estimated_fuel_liters=round(fuel_liters, 2),
        estimated_fuel_cost_inr=round(fuel_cost, 2),
        estimated_co2_kg=round(co2_kg, 2),
    )

@app.get("/dashboard/kpis", response_model=DashboardKPIs)
def get_dashboard_kpis(db: Session = Depends(get_db)):
    total_bins = db.query(func.count(Bin.id)).scalar() or 0
    critical_bins = db.query(func.count(Bin.id)).filter(Bin.fill_level >= 80).scalar() or 0
    total_vehicles = db.query(func.count(Vehicle.id)).scalar() or 0
    active_vehicles = db.query(func.count(Vehicle.id)).filter(Vehicle.status != "breakdown").scalar() or 0
    total_complaints = db.query(func.count(Complaint.id)).scalar() or 0
    pending_complaints = db.query(func.count(Complaint.id)).filter(Complaint.status == "pending").scalar() or 0
    total_waste = db.query(func.coalesce(func.sum(SensorReading.weight_kg), 0.0)).scalar()
    return DashboardKPIs(
        total_bins=total_bins,
        critical_bins=critical_bins,
        total_vehicles=total_vehicles,
        active_vehicles=active_vehicles,
        total_complaints=total_complaints,
        pending_complaints=pending_complaints,
        total_waste_recorded_kg=float(total_waste),
    )

# ---------- WEATHER ----------
@app.get("/weather/current", response_model=WeatherResponse)
async def get_weather(latitude: float = 19.076, longitude: float = 72.8777):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,precipitation,rain,weather_code",
    }
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
    except Exception:
        return WeatherResponse(
            latitude=latitude,
            longitude=longitude,
            temperature_c=None,
            rainfall_mm=None,
            rain_mm=None,
            weather_code=None,
            condition="Weather unavailable",
            flood_alert=False,
        )
    current = data.get("current", {})
    weather_code = current.get("weather_code")
    rainfall = current.get("rain") or 0.0
    code_map = {
        0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Fog", 48: "Depositing rime fog", 51: "Light drizzle",
        53: "Moderate drizzle", 55: "Dense drizzle", 61: "Slight rain",
        63: "Moderate rain", 65: "Heavy rain", 71: "Slight snow",
        80: "Rain showers", 95: "Thunderstorm",
    }
    condition = code_map.get(weather_code, "Unknown")
    return WeatherResponse(
        latitude=latitude,
        longitude=longitude,
        temperature_c=current.get("temperature_2m"),
        rainfall_mm=current.get("precipitation"),
        rain_mm=rainfall,
        weather_code=weather_code,
        condition=condition,
        flood_alert=rainfall >= 10.0,
    )

# ---------- ML CSV UPLOAD & READ ----------
def parse_float(val):
    if val is None or str(val).strip() == "":
        return None
    try:
        return float(val)
    except Exception:
        return None

@app.post("/ml/upload-priorities")
async def upload_bin_priorities(file: UploadFile = File(...), db: Session = Depends(get_db)):
    content = await file.read()
    text = content.decode("utf-8-sig", errors="ignore")
    reader = csv.DictReader(io.StringIO(text))
    latest_by_bin = {}
    for row in reader:
        bcode = (row.get("bin_id") or "").strip()
        if not bcode:
            continue
        ts = row.get("sensor_timestamp") or ""
        if bcode not in latest_by_bin or ts >= (latest_by_bin[bcode].get("sensor_timestamp") or ""):
            latest_by_bin[bcode] = row

    created_or_updated = 0
    for bcode, row in latest_by_bin.items():
        digits = re.sub(r"\D", "", bcode)
        bid = int(digits) if digits else (created_or_updated + 1)
        db_bin = db.query(Bin).filter(Bin.id == bid).first()
        if not db_bin:
            lat = 19.076 + ((bid % 10) - 4.5) * 0.01
            lon = 72.8777 + ((bid // 10) - 4.5) * 0.01
            db_bin = Bin(
                id=bid,
                location=f"Zone Bin {bcode}",
                latitude=round(lat, 6),
                longitude=round(lon, 6),
                status="active",
            )
            db.add(db_bin)

        fill = parse_float(row.get("fill_level_percent")) or parse_float(row.get("fill")) or 0
        db_bin.fill_level = int(round(fill))
        level = row.get("priority_level") or row.get("level")
        if level:
            db_bin.priority_level = level.strip().upper()

        score = None
        for k, v in row.items():
            if not k:
                continue
            kl = k.lower()
            if "priority_score" in kl or (kl == "score" or kl.endswith("_score")):
                score = parse_float(v)
                if score is not None:
                    break
        db_bin.priority_score = score if score is not None else float(fill)

        overflow_p = None
        for k, v in row.items():
            if not k:
                continue
            kl = k.lower()
            if "overflow" in kl and ("prob" in kl or "risk" in kl):
                overflow_p = parse_float(v)
                break
        if overflow_p is not None:
            db_bin.overflow_probability = overflow_p
        created_or_updated += 1

    db.commit()
    await manager.broadcast({"type": "priority_updated", "count": created_or_updated})
    return {"message": "Bin priorities uploaded successfully", "bins_updated": created_or_updated}

@app.post("/ml/upload-waste-forecast")
async def upload_waste_forecast(file: UploadFile = File(...), db: Session = Depends(get_db)):
    content = await file.read()
    text = content.decode("utf-8-sig", errors="ignore")
    reader = csv.DictReader(io.StringIO(text))
    db.query(WardPrediction).delete()
    db.commit()
    count = 0
    for row in reader:
        if not row:
            continue
        raw_ward = row.get("ward_id") or row.get("ward") or ""
        digits = re.sub(r"\D", "", str(raw_ward))
        ward_id = int(digits) if digits else (count + 1)
        ward_name = row.get("ward_name") or row.get("ward") or f"Ward {ward_id}"
        forecast_date = (
            row.get("forecast_date")
            or row.get("date")
            or row.get("sensor_timestamp")
            or "2026-12-28"
        )[:20]
        waste = (
            parse_float(row.get("predicted_waste_kg"))
            or parse_float(row.get("waste_kg"))
            or parse_float(row.get("forecast_waste_kg"))
            or parse_float(row.get("priority_score"))
            or 0.0
        )
        wp = WardPrediction(
            ward_id=ward_id,
            ward_name=str(ward_name),
            forecast_date=str(forecast_date),
            predicted_waste_kg=float(waste),
        )
        db.add(wp)
        count += 1
    db.commit()
    return {"message": "Ward predictions uploaded", "rows_imported": count}

@app.get("/ml/priorities")
def get_priorities(db: Session = Depends(get_db)):
    bins = db.query(Bin).order_by(Bin.priority_score.desc().nullslast()).all()
    return [
        {
            "bin_id": b.id,
            "location": b.location,
            "fill_level": b.fill_level,
            "overflow_probability": b.overflow_probability,
            "priority_score": b.priority_score,
            "priority_level": b.priority_level,
            "latitude": b.latitude,
            "longitude": b.longitude,
        }
        for b in bins
    ]

@app.get("/ml/waste-forecast", response_model=list[WardPredictionOut])
def get_waste_forecasts(ward_id: Optional[int] = None, db: Session = Depends(get_db)):
    query = db.query(WardPrediction)
    if ward_id is not None:
        query = query.filter(WardPrediction.ward_id == ward_id)
    return query.order_by(WardPrediction.forecast_date.asc()).all()

@app.get("/ml/days-to-full", response_model=list[DaysToFullOut])
def get_all_days_to_full(db: Session = Depends(get_db)):
    bins = db.query(Bin).all()
    return [compute_days_to_full(db, b) for b in bins]

@app.get("/ml/days-to-full/{bin_id}", response_model=DaysToFullOut)
def get_bin_days_to_full(bin_id: int, db: Session = Depends(get_db)):
    db_bin = db.query(Bin).filter(Bin.id == bin_id).first()
    if not db_bin:
        raise HTTPException(status_code=404, detail="Bin not found")
    return compute_days_to_full(db, db_bin)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)