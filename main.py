import os, io, csv, re, math, json, base64, hmac, hashlib, secrets, time
from pathlib import Path
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Depends, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File, Form, Header, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import create_engine, Column, Integer, Float, String, ForeignKey, DateTime, Text, Boolean, func, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker, Session, relationship
from pydantic import BaseModel
from datetime import datetime, timedelta
from typing import Optional, List
import uvicorn

load_dotenv()
SQLALCHEMY_DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./ps54.db")
connect_args = {"check_same_thread": False} if SQLALCHEMY_DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

JWT_SECRET = os.getenv("JWT_SECRET", "ps54-super-secret-key-change-me")
JWT_EXPIRE_HOURS = 24
ML_DIR = Path(os.getenv("ML_MODEL_DIR", "ml_models"))

try:
    import joblib
    HAS_JOBLIB = True
except Exception:
    HAS_JOBLIB = False

class Base(DeclarativeBase):
    pass

# ---------- TABLES ----------
class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, nullable=False, index=True)
    hashed_password = Column(String, nullable=False)
    full_name = Column(String, nullable=True)
    role = Column(String, default="citizen")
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

class Route(Base):
    __tablename__ = "routes"
    id = Column(Integer, primary_key=True, index=True)
    vehicle_id = Column(Integer, ForeignKey("vehicles.id"), nullable=True)
    status = Column(String, default="planned")
    total_distance_km = Column(Float, default=0.0)
    estimated_time_min = Column(Float, default=0.0)
    total_load_kg = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)
    stops = relationship("RouteStop", back_populates="route", cascade="all, delete-orphan")

class RouteStop(Base):
    __tablename__ = "route_stops"
    id = Column(Integer, primary_key=True, index=True)
    route_id = Column(Integer, ForeignKey("routes.id"), nullable=False)
    bin_id = Column(Integer, ForeignKey("bins.id"), nullable=False)
    stop_order = Column(Integer, nullable=False)
    priority_level = Column(String, nullable=True)
    estimated_arrival_min = Column(Float, default=0.0)
    distance_from_prev_km = Column(Float, default=0.0)
    status = Column(String, default="pending")
    route = relationship("Route", back_populates="stops")

class BlockedRoad(Base):
    __tablename__ = "blocked_roads"
    id = Column(Integer, primary_key=True, index=True)
    label = Column(String, nullable=True)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    radius_km = Column(Float, default=0.5)
    reason = Column(String, default="blocked")
    active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)

# ---------- AUTH HELPERS ----------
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
    payload = {"sub": user_id, "role": role, "email": email, "exp": int(time.time()) + JWT_EXPIRE_HOURS * 3600}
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
        if not hmac.compare_digest(expected_sig, b64url_decode(s_b64)):
            raise ValueError("Invalid signature")
        payload = json.loads(b64url_decode(p_b64).decode())
        if payload.get("exp", 0) < int(time.time()):
            raise ValueError("Expired")
        return payload
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

# ---------- SCHEMAS ----------
class UserRegister(BaseModel):
    email: str
    password: str
    full_name: Optional[str] = None
    role: str = "citizen"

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

class WastePredictRequest(BaseModel):
    ward_id: int
    forecast_date: Optional[str] = None
    day_of_week: Optional[int] = None
    is_weekend: Optional[int] = None
    area_type: Optional[str] = "residential"
    population_census2011: Optional[float] = None
    population_density_census2011: Optional[float] = None
    previous_day_waste: Optional[float] = None
    previous_7_day_avg: Optional[float] = None
    use_historical_features: bool = False

class OverflowPredictRequest(BaseModel):
    bin_id: Optional[int] = None
    fill: float
    weight: Optional[float] = None
    capacity: Optional[float] = 100.0
    previous_fill: Optional[float] = None
    fill_rate: Optional[float] = None
    minutes_since_collection: Optional[float] = None
    hour: Optional[int] = None
    waste_type: Optional[str] = "mixed"
    weekday: Optional[int] = None

class PriorityBinRequest(BaseModel):
    fill: float
    overflow_probability: Optional[float] = None
    complaint_score: Optional[float] = None

class PriorityWardRequest(BaseModel):
    predicted_waste_kg: float
    complaint_score: Optional[float] = None
    population_density_census2011: Optional[float] = None
    max_waste_reference: Optional[float] = None

class OptimizeRouteRequest(BaseModel):
    max_bins: int = 25
    min_fill_level: int = 75
    vehicle_ids: Optional[List[int]] = None
    blocked_lat: Optional[float] = None
    blocked_lon: Optional[float] = None
    blocked_radius_km: float = 0.5
    use_osrm: bool = False

class RecalculateRouteRequest(BaseModel):
    reason: str = "dynamic_update"
    vehicle_id: Optional[int] = None
    complaint_id: Optional[int] = None
    blocked_road_id: Optional[int] = None

class BlockedRoadCreate(BaseModel):
    label: str
    latitude: float
    longitude: float
    radius_km: float = 0.5
    reason: str = "blocked"

class RouteStopOut(BaseModel):
    stop_id: Optional[int] = None
    stop_order: int
    bin_id: int
    location: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    fill_level: Optional[int] = None
    priority_level: Optional[str] = None
    distance_from_prev_km: float
    estimated_arrival_min: float
    status: str

class RouteOut(BaseModel):
    route_id: int
    vehicle_id: Optional[int]
    registration_number: Optional[str] = None
    status: str
    total_distance_km: float
    estimated_time_min: float
    total_load_kg: float
    stops_count: int
    stops: List[RouteStopOut]

class RouteCompareOut(BaseModel):
    bins_served: int
    fixed_route_distance_km: float
    optimized_route_distance_km: float
    distance_saved_km: float
    distance_saved_percent: float
    fixed_time_min: float
    optimized_time_min: float
    time_saved_min: float
    fuel_saved_liters: float
    cost_saved_inr: float
    co2_saved_kg: float

# ---------- WEBSOCKET ----------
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
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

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
    user = db.query(User).filter(User.id == payload.get("sub")).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user

# ---------- HELPERS ----------
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlon/2)**2
    return 2 * R * math.asin(math.sqrt(a))

def priority_rank(p):
    return {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}.get((p or "").upper(), 1)

def estimate_bin_load_kg(b):
    return round(max(5.0, (float(b.fill_level or 0)/100.0)*60.0), 2)

def level_from_score(score):
    if score >= 80: return "CRITICAL"
    if score >= 60: return "HIGH"
    if score >= 40: return "MEDIUM"
    return "LOW"

def extract_exif_metadata(file_bytes):
    exif_lat = exif_lon = photo_taken_at = None
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(file_bytes))
        exif = img.getexif()
        if exif:
            gps_info = exif.get_ifd(0x8825)
            if gps_info:
                def to_deg(vals):
                    d, m, s = [float(v) for v in vals]
                    return d + (m/60.0) + (s/3600.0)
                lat_vals, lat_ref = gps_info.get(2), gps_info.get(1)
                lon_vals, lon_ref = gps_info.get(4), gps_info.get(3)
                if lat_vals and lon_vals:
                    lat, lon = to_deg(lat_vals), to_deg(lon_vals)
                    if lat_ref in ("S", "s"): lat = -lat
                    if lon_ref in ("W", "w"): lon = -lon
                    exif_lat, exif_lon = round(lat, 6), round(lon, 6)
            exif_ifd = exif.get_ifd(0x8769)
            if exif_ifd and 36867 in exif_ifd:
                photo_taken_at = str(exif_ifd.get(36867))
            elif exif.get(36867):
                photo_taken_at = str(exif.get(36867))
    except Exception:
        pass
    return exif_lat, exif_lon, photo_taken_at

def verify_area_logic(db, clicked_lat, clicked_lon, exif_lat=None, exif_lon=None, photo_taken_at=None):
    notes, score, metadata_verified = [], 0.0, False
    if exif_lat is None or exif_lon is None:
        return {"metadata_verified": False, "area_verified": False, "verification_score": 0.0,
                "nearest_bin_id": None, "nearest_bin_distance_km": None, "gps_match_distance_km": None,
                "note": "REJECTED: Photo has no EXIF GPS metadata."}
    in_bounds = (18.80 <= exif_lat <= 19.35) and (72.70 <= exif_lon <= 73.10)
    if in_bounds:
        score += 35; notes.append("EXIF GPS within municipal region")
    else:
        notes.append("EXIF GPS outside municipal bounds")
    gps_diff = haversine_km(clicked_lat, clicked_lon, exif_lat, exif_lon)
    if gps_diff <= 0.2:
        score += 30; metadata_verified = True; notes.append(f"EXIF GPS matches clicked GPS ({gps_diff:.3f} km)")
    else:
        notes.append(f"EXIF GPS does NOT match clicked GPS (diff {gps_diff:.2f} km)")
    bins = db.query(Bin).all()
    nearest_bin, nearest_dist = None, None
    for b in bins:
        d = haversine_km(exif_lat, exif_lon, b.latitude, b.longitude)
        if nearest_dist is None or d < nearest_dist:
            nearest_dist, nearest_bin = d, b
    if nearest_dist is not None:
        if nearest_dist <= 0.5:
            score += 20; notes.append(f"Near known bin #{nearest_bin.id} ({nearest_dist:.3f} km)")
        elif nearest_dist <= 2.0:
            score += 10; notes.append(f"Moderately near bin #{nearest_bin.id} ({nearest_dist:.3f} km)")
        else:
            notes.append(f"Far from known bins ({nearest_dist:.2f} km)")
    cutoff = datetime.utcnow() - timedelta(hours=24)
    recent = db.query(Complaint).filter(Complaint.created_at >= cutoff).all()
    if any(haversine_km(exif_lat, exif_lon, c.latitude, c.longitude) <= 0.1 for c in recent):
        notes.append("Duplicate complaint already exists nearby in last 24h")
    else:
        score += 15; notes.append("No nearby duplicate complaint")
    if photo_taken_at:
        score += 5; notes.append(f"Photo timestamp present: {photo_taken_at}")
    else:
        notes.append("No DateTimeOriginal timestamp in EXIF")
    return {"metadata_verified": metadata_verified, "area_verified": bool(in_bounds and metadata_verified and score >= 60.0),
            "verification_score": round(min(score, 100.0), 2),
            "nearest_bin_id": nearest_bin.id if nearest_bin else None,
            "nearest_bin_distance_km": round(nearest_dist, 3) if nearest_dist is not None else None,
            "gps_match_distance_km": round(gps_diff, 3), "note": "; ".join(notes)}

def compute_days_to_full(db, bin_obj):
    fill = max(0, min(100, int(bin_obj.fill_level or 0)))
    remaining = max(0.0, 100.0 - float(fill))
    if remaining == 0:
        return DaysToFullOut(bin_id=bin_obj.id, location=bin_obj.location, current_fill_level=fill,
                             remaining_fill_percent=0.0, estimated_daily_fill_percent=0.0,
                             estimated_days_to_full=0.0, estimated_hours_to_full=0.0,
                             method="already_full", used_iot_sensor=False, notes="Bin is already full")
    readings = db.query(SensorReading).filter(SensorReading.bin_id == bin_obj.id).order_by(SensorReading.recorded_at.asc()).all()
    if len(readings) >= 2:
        first, last = readings[0], readings[-1]
        dt_days = (last.recorded_at - first.recorded_at).total_seconds() / 86400.0
        if dt_days > 0.001:
            rate = (float(last.fill_level) - float(first.fill_level)) / dt_days
            if rate > 0:
                days = remaining / rate
                return DaysToFullOut(bin_id=bin_obj.id, location=bin_obj.location, current_fill_level=fill,
                                     remaining_fill_percent=round(remaining, 2), estimated_daily_fill_percent=round(rate, 2),
                                     estimated_days_to_full=round(days, 2), estimated_hours_to_full=round(days*24.0, 1),
                                     method="iot_sensor_trend", used_iot_sensor=True, notes="Calculated from recent sensor trend")
    total_bins = db.query(func.count(Bin.id)).scalar() or 1
    wards = db.query(WardPrediction).all()
    daily_rate = 15.0; note = "Estimated using default prototype fill rate"
    if wards:
        avg_waste = sum(w.predicted_waste_kg for w in wards) / len(wards)
        daily_rate = max(5.0, min(avg_waste / max(total_bins, 1), 50.0))
        note = f"Estimated from ward waste forecast average across {total_bins} bins"
    if bin_obj.overflow_probability is not None:
        p = float(bin_obj.overflow_probability)
        p = p/100.0 if p > 1.0 else p
        p = max(0.0, min(1.0, p))
        daily_rate *= (0.8 + 0.4*p)
        note += f"; adjusted by overflow_probability={round(p,2)}"
    days = remaining / max(daily_rate, 1.0)
    return DaysToFullOut(bin_id=bin_obj.id, location=bin_obj.location, current_fill_level=fill,
                         remaining_fill_percent=round(remaining, 2), estimated_daily_fill_percent=round(daily_rate, 2),
                         estimated_days_to_full=round(days, 2), estimated_hours_to_full=round(days*24.0, 1),
                         method="rule_based_ward_forecast", used_iot_sensor=False, notes=note)

def road_distance_km(lat1, lon1, lat2, lon2, use_osrm=False):
    if use_osrm:
        try:
            url = f"http://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}?overview=false"
            with httpx.Client(timeout=2.0) as client:
                r = client.get(url)
                if r.status_code == 200 and r.json().get("routes"):
                    return float(r.json()["routes"][0]["distance"]) / 1000.0
        except Exception:
            pass
    return haversine_km(lat1, lon1, lat2, lon2) * 1.25

def optimize_stop_order(start_lat, start_lon, stops, use_osrm=False):
    if not stops: return []
    remaining = list(stops); ordered = []; cur_lat, cur_lon = start_lat, start_lon
    while remaining:
        ni, nd = 0, None
        for i, b in enumerate(remaining):
            d = road_distance_km(cur_lat, cur_lon, b.latitude, b.longitude, use_osrm)
            if nd is None or d < nd: nd, ni = d, i
        chosen = remaining.pop(ni); ordered.append(chosen); cur_lat, cur_lon = chosen.latitude, chosen.longitude
    return ordered

def serialize_route(r, db):
    stops_out = []
    for s in sorted(r.stops, key=lambda x: x.stop_order):
        b = db.query(Bin).filter(Bin.id == s.bin_id).first()
        stops_out.append(RouteStopOut(stop_id=s.id, stop_order=s.stop_order, bin_id=s.bin_id,
            location=b.location if b else None, latitude=b.latitude if b else None, longitude=b.longitude if b else None,
            fill_level=b.fill_level if b else None, priority_level=s.priority_level,
            distance_from_prev_km=round(s.distance_from_prev_km or 0, 3),
            estimated_arrival_min=round(s.estimated_arrival_min or 0, 1), status=s.status))
    v = db.query(Vehicle).filter(Vehicle.id == r.vehicle_id).first() if r.vehicle_id else None
    return RouteOut(route_id=r.id, vehicle_id=r.vehicle_id, registration_number=v.registration_number if v else None,
        status=r.status, total_distance_km=round(r.total_distance_km or 0, 2),
        estimated_time_min=round(r.estimated_time_min or 0, 1), total_load_kg=round(r.total_load_kg or 0, 2),
        stops_count=len(stops_out), stops=stops_out)

def ensure_demo_vehicles(db):
    if db.query(Vehicle).count() == 0:
        db.add_all([
            Vehicle(registration_number="MH01AB0001", driver_name="Ravi", capacity_kg=1000.0, latitude=19.076, longitude=72.8777, status="available"),
            Vehicle(registration_number="MH01AB0002", driver_name="Amit", capacity_kg=1000.0, latitude=19.090, longitude=72.890, status="available"),
            Vehicle(registration_number="MH01AB0003", driver_name="Suresh", capacity_kg=1000.0, latitude=19.060, longitude=72.860, status="available"),
        ])
        db.commit()

# ---------- ROUTES ----------
@app.get("/")
def home(): return {"message": "Backend is working"}

@app.get("/health")
def health(): return {"status": "ok"}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True: await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)

@app.post("/auth/register", response_model=UserOut)
def register(user: UserRegister, db: Session = Depends(get_db)):
    email = user.email.strip().lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=400, detail="Email already registered")
    role = (user.role or "citizen").strip().lower()
    if role not in ("admin", "driver", "citizen"):
        raise HTTPException(status_code=400, detail="Invalid role")
    u = User(email=email, hashed_password=hash_password(user.password), full_name=user.full_name, role=role)
    db.add(u); db.commit(); db.refresh(u)
    return u

@app.post("/auth/login", response_model=TokenResponse)
def login(c: UserLogin, db: Session = Depends(get_db)):
    u = db.query(User).filter(User.email == c.email.strip().lower()).first()
    if not u or not verify_password(c.password, u.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = create_access_token(u.id, u.role, u.email)
    return TokenResponse(access_token=token, role=u.role, user_id=u.id, full_name=u.full_name)

@app.get("/auth/me", response_model=UserOut)
def me(u: User = Depends(get_current_user)): return u

@app.get("/auth/users", response_model=list[UserOut])
def list_users(db: Session = Depends(get_db)): return db.query(User).all()

@app.get("/bins", response_model=list[BinOut])
def get_bins(db: Session = Depends(get_db)): return db.query(Bin).all()

@app.get("/bins/{bin_id}", response_model=BinOut)
def get_bin(bin_id: int, db: Session = Depends(get_db)):
    b = db.query(Bin).filter(Bin.id == bin_id).first()
    if not b: raise HTTPException(status_code=404, detail="Bin not found")
    return b

@app.post("/bins", response_model=BinOut)
def add_bin(new_bin: BinCreate, db: Session = Depends(get_db)):
    b = Bin(**new_bin.model_dump()); db.add(b); db.commit(); db.refresh(b); return b

@app.patch("/bins/{bin_id}", response_model=BinOut)
def update_fill(bin_id: int, update: FillUpdate, db: Session = Depends(get_db)):
    b = db.query(Bin).filter(Bin.id == bin_id).first()
    if not b: raise HTTPException(status_code=404, detail="Bin not found")
    b.fill_level = update.fill_level; db.commit(); db.refresh(b); return b

@app.post("/bins/{bin_id}/readings", response_model=ReadingOut)
async def add_reading(bin_id: int, reading: ReadingCreate, db: Session = Depends(get_db)):
    b = db.query(Bin).filter(Bin.id == bin_id).first()
    if not b: raise HTTPException(status_code=404, detail="Bin not found")
    r = SensorReading(bin_id=bin_id, fill_level=reading.fill_level, weight_kg=reading.weight_kg)
    db.add(r); b.fill_level = reading.fill_level; db.commit(); db.refresh(r)
    await manager.broadcast({"type": "bin_update", "bin_id": bin_id, "fill_level": reading.fill_level})
    return r

@app.get("/bins/{bin_id}/readings", response_model=list[ReadingOut])
def get_readings(bin_id: int, db: Session = Depends(get_db)):
    return db.query(SensorReading).filter(SensorReading.bin_id == bin_id).all()

@app.post("/complaints/check-photo-metadata", response_model=PhotoMetadataCheckOut)
async def check_photo_metadata(file: UploadFile = File(...), latitude: float = Form(19.076), longitude: float = Form(72.8777), db: Session = Depends(get_db)):
    content = await file.read()
    exif_lat, exif_lon, taken_at = extract_exif_metadata(content)
    ver = verify_area_logic(db, latitude, longitude, exif_lat, exif_lon, taken_at)
    return PhotoMetadataCheckOut(exif_latitude=exif_lat, exif_longitude=exif_lon, photo_taken_at=taken_at,
        has_gps_metadata=bool(exif_lat is not None and exif_lon is not None),
        gps_match_distance_km=ver["gps_match_distance_km"], metadata_verified=ver["metadata_verified"],
        area_verified=ver["area_verified"], verification_score=ver["verification_score"],
        nearest_bin_id=ver["nearest_bin_id"], nearest_bin_distance_km=ver["nearest_bin_distance_km"],
        verification_note=ver["note"])

@app.post("/complaints", response_model=ComplaintOut)
async def create_complaint(c: ComplaintCreate, db: Session = Depends(get_db)):
    dc = Complaint(**c.model_dump(), area_verified=False, metadata_verified=False, verification_score=0.0,
                   verification_note="No photo uploaded")
    db.add(dc); db.commit(); db.refresh(dc)
    await manager.broadcast({"type": "new_complaint", "complaint_id": dc.id, "category": dc.category, "area_verified": dc.area_verified})
    return dc

@app.post("/complaints/with-image", response_model=ComplaintOut)
async def create_complaint_with_image(citizen_name: str = Form("Citizen"), category: str = Form("overflow"),
    description: str = Form(...), latitude: float = Form(...), longitude: float = Form(...),
    file: UploadFile = File(...), db: Session = Depends(get_db)):
    content = await file.read()
    exif_lat, exif_lon, taken_at = extract_exif_metadata(content)
    ver = verify_area_logic(db, latitude, longitude, exif_lat, exif_lon, taken_at)
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", file.filename or "upload.jpg")
    saved_path = UPLOAD_DIR / f"{int(datetime.utcnow().timestamp())}_{safe_name}"
    saved_path.write_bytes(content)
    dc = Complaint(citizen_name=citizen_name, category=category, description=description, latitude=latitude,
        longitude=longitude, image_url=f"/uploads/{saved_path.name}", status="pending",
        area_verified=ver["area_verified"], metadata_verified=ver["metadata_verified"],
        verification_score=ver["verification_score"], nearest_bin_id=ver["nearest_bin_id"],
        nearest_bin_distance_km=ver["nearest_bin_distance_km"], exif_latitude=exif_lat, exif_longitude=exif_lon,
        gps_match_distance_km=ver["gps_match_distance_km"], photo_taken_at=taken_at, verification_note=ver["note"])
    db.add(dc); db.commit(); db.refresh(dc)
    await manager.broadcast({"type": "new_complaint", "complaint_id": dc.id, "category": dc.category, "area_verified": dc.area_verified})
    return dc

@app.get("/complaints", response_model=list[ComplaintOut])
def get_complaints(status: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(Complaint)
    if status: q = q.filter(Complaint.status == status)
    return q.all()

@app.patch("/complaints/{complaint_id}/status", response_model=ComplaintOut)
def update_complaint_status(complaint_id: int, update: ComplaintStatusUpdate, db: Session = Depends(get_db)):
    c = db.query(Complaint).filter(Complaint.id == complaint_id).first()
    if not c: raise HTTPException(status_code=404, detail="Complaint not found")
    c.status = update.status; db.commit(); db.refresh(c); return c

@app.post("/vehicles", response_model=VehicleOut)
def add_vehicle(v: VehicleCreate, db: Session = Depends(get_db)):
    dv = Vehicle(**v.model_dump()); db.add(dv); db.commit(); db.refresh(dv); return dv

@app.get("/vehicles", response_model=list[VehicleOut])
def get_vehicles(status: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(Vehicle)
    if status: q = q.filter(Vehicle.status == status)
    return q.all()

@app.patch("/vehicles/{vehicle_id}/location", response_model=VehicleOut)
async def update_vehicle_location(vehicle_id: int, loc: VehicleLocationUpdate, db: Session = Depends(get_db)):
    v = db.query(Vehicle).filter(Vehicle.id == vehicle_id).first()
    if not v: raise HTTPException(status_code=404, detail="Vehicle not found")
    v.latitude = loc.latitude; v.longitude = loc.longitude
    if loc.current_load_kg is not None: v.current_load_kg = loc.current_load_kg
    if loc.status is not None: v.status = loc.status
    db.commit(); db.refresh(v)
    await manager.broadcast({"type": "vehicle_location", "vehicle_id": vehicle_id, "latitude": loc.latitude, "longitude": loc.longitude, "status": v.status})
    return v

@app.patch("/vehicles/{vehicle_id}/status", response_model=VehicleOut)
def update_vehicle_status(vehicle_id: int, update: VehicleStatusUpdate, db: Session = Depends(get_db)):
    v = db.query(Vehicle).filter(Vehicle.id == vehicle_id).first()
    if not v: raise HTTPException(status_code=404, detail="Vehicle not found")
    v.status = update.status
    if update.current_load_kg is not None: v.current_load_kg = update.current_load_kg
    db.commit(); db.refresh(v); return v

@app.post("/collections", response_model=CollectionOut)
async def add_collection(r: CollectionCreate, db: Session = Depends(get_db)):
    b = db.query(Bin).filter(Bin.id == r.bin_id).first()
    if not b: raise HTTPException(status_code=404, detail="Bin not found")
    rec = CollectionRecord(**r.model_dump()); db.add(rec); b.fill_level = 0; db.commit(); db.refresh(rec)
    await manager.broadcast({"type": "bin_collected", "bin_id": r.bin_id, "waste_collected_kg": r.waste_collected_kg})
    return rec

@app.get("/collections", response_model=list[CollectionOut])
def get_collections(db: Session = Depends(get_db)): return db.query(CollectionRecord).all()

@app.get("/analytics/fuel", response_model=FuelAnalytics)
def get_fuel_analytics(db: Session = Depends(get_db)):
    tc = db.query(func.count(CollectionRecord.id)).scalar() or 0
    td = db.query(func.coalesce(func.sum(CollectionRecord.distance_km), 0.0)).scalar() or 0.0
    tw = db.query(func.coalesce(func.sum(CollectionRecord.waste_collected_kg), 0.0)).scalar() or 0.0
    fl = td * 0.25
    return FuelAnalytics(total_collections=tc, total_distance_km=float(td), total_waste_collected_kg=float(tw),
                         estimated_fuel_liters=round(fl, 2), estimated_fuel_cost_inr=round(fl*90.0, 2), estimated_co2_kg=round(fl*2.68, 2))

@app.get("/dashboard/kpis", response_model=DashboardKPIs)
def get_dashboard_kpis(db: Session = Depends(get_db)):
    return DashboardKPIs(
        total_bins=db.query(func.count(Bin.id)).scalar() or 0,
        critical_bins=db.query(func.count(Bin.id)).filter(Bin.fill_level >= 80).scalar() or 0,
        total_vehicles=db.query(func.count(Vehicle.id)).scalar() or 0,
        active_vehicles=db.query(func.count(Vehicle.id)).filter(Vehicle.status != "breakdown").scalar() or 0,
        total_complaints=db.query(func.count(Complaint.id)).scalar() or 0,
        pending_complaints=db.query(func.count(Complaint.id)).filter(Complaint.status == "pending").scalar() or 0,
        total_waste_recorded_kg=float(db.query(func.coalesce(func.sum(SensorReading.weight_kg), 0.0)).scalar() or 0.0))

@app.get("/weather/current", response_model=WeatherResponse)
async def get_weather(latitude: float = 19.076, longitude: float = 72.8777):
    params = {"latitude": latitude, "longitude": longitude, "current": "temperature_2m,precipitation,rain,weather_code"}
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get("https://api.open-meteo.com/v1/forecast", params=params)
            resp.raise_for_status(); data = resp.json()
    except Exception:
        return WeatherResponse(latitude=latitude, longitude=longitude, temperature_c=None, rainfall_mm=None, rain_mm=None, weather_code=None, condition="Weather unavailable", flood_alert=False)
    cur = data.get("current", {}); wc = cur.get("weather_code"); rain = cur.get("rain") or 0.0
    cmap = {0:"Clear sky",1:"Mainly clear",2:"Partly cloudy",3:"Overcast",45:"Fog",48:"Rime fog",51:"Light drizzle",53:"Moderate drizzle",55:"Dense drizzle",61:"Slight rain",63:"Moderate rain",65:"Heavy rain",71:"Slight snow",80:"Rain showers",95:"Thunderstorm"}
    return WeatherResponse(latitude=latitude, longitude=longitude, temperature_c=cur.get("temperature_2m"), rainfall_mm=cur.get("precipitation"), rain_mm=rain, weather_code=wc, condition=cmap.get(wc, "Unknown"), flood_alert=rain >= 10.0)

def parse_float(val):
    if val is None or str(val).strip() == "": return None
    try: return float(val)
    except Exception: return None

@app.post("/ml/upload-priorities")
async def upload_bin_priorities(file: UploadFile = File(...), db: Session = Depends(get_db)):
    text_data = (await file.read()).decode("utf-8-sig", errors="ignore")
    reader = csv.DictReader(io.StringIO(text_data))
    latest = {}
    for row in reader:
        bc = (row.get("bin_id") or "").strip()
        if not bc: continue
        ts = row.get("sensor_timestamp") or ""
        if bc not in latest or ts >= (latest[bc].get("sensor_timestamp") or ""): latest[bc] = row
    count = 0
    for bc, row in latest.items():
        digits = re.sub(r"\D", "", bc); bid = int(digits) if digits else (count + 1)
        b = db.query(Bin).filter(Bin.id == bid).first()
        if not b:
            b = Bin(id=bid, location=f"Zone Bin {bc}", latitude=round(19.076+((bid%10)-4.5)*0.01, 6), longitude=round(72.8777+((bid//10)-4.5)*0.01, 6), status="active")
            db.add(b)
        fill = parse_float(row.get("fill_level_percent")) or parse_float(row.get("fill")) or 0
        b.fill_level = int(round(fill))
        lv = row.get("priority_level") or row.get("level")
        if lv: b.priority_level = lv.strip().upper()
        sc = None
        for k, v in row.items():
            if k and ("priority_score" in k.lower() or k.lower().endswith("score")):
                sc = parse_float(v)
                if sc is not None: break
        b.priority_score = sc if sc is not None else float(fill)
        for k, v in row.items():
            if k and "overflow" in k.lower() and ("prob" in k.lower() or "risk" in k.lower()):
                op = parse_float(v)
                if op is not None: b.overflow_probability = op; break
        count += 1
    db.commit(); await manager.broadcast({"type": "priority_updated", "count": count})
    return {"message": "Bin priorities uploaded", "bins_updated": count}

@app.post("/ml/upload-waste-forecast")
async def upload_waste_forecast(file: UploadFile = File(...), db: Session = Depends(get_db)):
    text_data = (await file.read()).decode("utf-8-sig", errors="ignore")
    reader = csv.DictReader(io.StringIO(text_data))
    db.query(WardPrediction).delete(); db.commit()
    count = 0
    for row in reader:
        if not row: continue
        raw = row.get("ward_id") or row.get("ward") or ""
        digits = re.sub(r"\D", "", str(raw)); wid = int(digits) if digits else (count + 1)
        wname = row.get("ward_name") or row.get("ward") or f"Ward {wid}"
        fdate = (row.get("forecast_date") or row.get("date") or row.get("sensor_timestamp") or "2026-12-28")[:20]
        waste = parse_float(row.get("predicted_waste_kg")) or parse_float(row.get("waste_kg")) or parse_float(row.get("forecast_waste_kg")) or parse_float(row.get("priority_score")) or 0.0
        db.add(WardPrediction(ward_id=wid, ward_name=str(wname), forecast_date=str(fdate), predicted_waste_kg=float(waste)))
        count += 1
    db.commit(); return {"message": "Ward predictions uploaded", "rows_imported": count}

@app.get("/ml/priorities")
def get_priorities(db: Session = Depends(get_db)):
    bins = db.query(Bin).order_by(Bin.priority_score.desc().nullslast()).all()
    return [{"bin_id": b.id, "location": b.location, "fill_level": b.fill_level, "overflow_probability": b.overflow_probability,
             "priority_score": b.priority_score, "priority_level": b.priority_level, "latitude": b.latitude, "longitude": b.longitude} for b in bins]

@app.get("/ml/waste-forecast", response_model=list[WardPredictionOut])
def get_waste_forecasts(ward_id: Optional[int] = None, db: Session = Depends(get_db)):
    q = db.query(WardPrediction)
    if ward_id is not None: q = q.filter(WardPrediction.ward_id == ward_id)
    return q.order_by(WardPrediction.forecast_date.asc()).all()

@app.get("/ml/days-to-full", response_model=list[DaysToFullOut])
def get_all_days_to_full(db: Session = Depends(get_db)):
    return [compute_days_to_full(db, b) for b in db.query(Bin).all()]

@app.get("/ml/days-to-full/{bin_id}", response_model=DaysToFullOut)
def get_bin_days_to_full(bin_id: int, db: Session = Depends(get_db)):
    b = db.query(Bin).filter(Bin.id == bin_id).first()
    if not b: raise HTTPException(status_code=404, detail="Bin not found")
    return compute_days_to_full(db, b)

@app.post("/ml/waste/predict")
def predict_waste(req: WastePredictRequest, db: Session = Depends(get_db)):
    model_path = ML_DIR / "best_waste_model.joblib"
    if HAS_JOBLIB and model_path.exists():
        try:
            import pandas as pd
            model = joblib.load(model_path)
            dt = datetime.fromisoformat(req.forecast_date) if req.forecast_date else datetime.utcnow()
            dow = req.day_of_week if req.day_of_week is not None else dt.weekday()
            row = {"ward_id": req.ward_id, "day_of_week": dow, "is_weekend": req.is_weekend if req.is_weekend is not None else int(dow >= 5),
                   "area_type": req.area_type or "residential", "population_census2011": req.population_census2011 or 100000.0,
                   "population_density_census2011": req.population_density_census2011 or 20000.0}
            if req.use_historical_features and req.previous_day_waste is not None and req.previous_7_day_avg is not None:
                row["previous_day_waste"] = req.previous_day_waste
                row["previous_7_day_avg"] = req.previous_7_day_avg
            X = pd.DataFrame([row])
            if hasattr(model, "feature_names_in_"):
                for col in model.feature_names_in_:
                    if col not in X.columns: X[col] = 0
                X = X[list(model.feature_names_in_)]
            pred = float(model.predict(X)[0])
            return {"predicted_waste_kg": round(pred, 2), "ward_id": req.ward_id, "forecast_date": dt.strftime("%Y-%m-%d"),
                    "model_used": "best_waste_model.joblib", "data_provenance": "synthetic_prototype"}
        except Exception:
            pass
    wp = db.query(WardPrediction).filter(WardPrediction.ward_id == req.ward_id).order_by(WardPrediction.forecast_date.desc()).first()
    pred = float(wp.predicted_waste_kg) if wp else round((req.population_census2011 or 100000.0) * 0.00035, 2)
    return {"predicted_waste_kg": pred, "ward_id": req.ward_id, "forecast_date": req.forecast_date or datetime.utcnow().strftime("%Y-%m-%d"),
            "model_used": "ward_predictions_db_or_rule_fallback", "data_provenance": "synthetic_prototype"}

@app.post("/ml/overflow/predict")
def predict_overflow(req: OverflowPredictRequest, db: Session = Depends(get_db)):
    model_path = ML_DIR / "selected_overflow_model.joblib"
    if HAS_JOBLIB and model_path.exists():
        try:
            import pandas as pd
            model = joblib.load(model_path)
            prev = req.previous_fill if req.previous_fill is not None else max(0.0, req.fill - 5.0)
            row = {"fill": req.fill, "weight": req.weight or (req.fill*0.5), "capacity": req.capacity or 100.0,
                   "previous_fill": prev, "fill_rate": req.fill_rate if req.fill_rate is not None else (req.fill - prev),
                   "minutes_since_collection": req.minutes_since_collection if req.minutes_since_collection is not None else 120.0,
                   "hour": req.hour if req.hour is not None else datetime.utcnow().hour,
                   "waste_type": req.waste_type or "mixed",
                   "weekday": req.weekday if req.weekday is not None else datetime.utcnow().weekday()}
            X = pd.DataFrame([row])
            if hasattr(model, "feature_names_in_"):
                for col in model.feature_names_in_:
                    if col not in X.columns: X[col] = 0
                X = X[list(model.feature_names_in_)]
            prob = float(model.predict_proba(X)[0][1]) if hasattr(model, "predict_proba") else float(model.predict(X)[0])
            prob = max(0.0, min(1.0, prob))
            lv = "CRITICAL" if prob >= 0.75 else "HIGH" if prob >= 0.5 else "MEDIUM" if prob >= 0.25 else "LOW"
            return {"overflow_probability": round(prob, 4), "predicted_class": int(prob >= 0.5), "risk_level": lv,
                    "horizon_minutes": 60, "model_used": "selected_overflow_model.joblib", "data_provenance": "inherited_simulated_labels"}
        except Exception:
            pass
    fill_norm = max(0.0, min(1.0, req.fill / 100.0))
    rate = req.fill_rate if req.fill_rate is not None else 8.0
    prob = max(0.0, min(1.0, fill_norm*0.8 + min(rate/30.0, 0.35)*0.2))
    lv = "CRITICAL" if prob >= 0.75 else "HIGH" if prob >= 0.5 else "MEDIUM" if prob >= 0.25 else "LOW"
    return {"overflow_probability": round(prob, 4), "predicted_class": int(prob >= 0.5), "risk_level": lv,
            "horizon_minutes": 60, "model_used": "rule_based_fallback", "data_provenance": "synthetic_prototype"}

@app.post("/ml/priority/bin")
def priority_bin(req: PriorityBinRequest):
    parts = [(0.30, max(0.0, min(100.0, req.fill)))]
    if req.overflow_probability is not None:
        p = req.overflow_probability/100.0 if req.overflow_probability > 1.0 else req.overflow_probability
        parts.append((0.30, max(0.0, min(100.0, p*100.0))))
    if req.complaint_score is not None:
        parts.append((0.10, max(0.0, min(100.0, req.complaint_score))))
    tw = sum(w for w, _ in parts)
    score = sum((w/tw)*v for w, v in parts)
    return {"priority_score": round(score, 2), "priority_level": level_from_score(score), "reasons": {"weights_renormalized": True}}

@app.post("/ml/priority/ward")
def priority_ward(req: PriorityWardRequest):
    ref = req.max_waste_reference or 300000.0
    parts = [(0.20, max(0.0, min(100.0, (req.predicted_waste_kg/ref)*100.0)))]
    if req.complaint_score is not None:
        parts.append((0.10, max(0.0, min(100.0, req.complaint_score))))
    if req.population_density_census2011 is not None:
        parts.append((0.10, max(0.0, min(100.0, (req.population_density_census2011/50000.0)*100.0))))
    tw = sum(w for w, _ in parts)
    score = sum((w/tw)*v for w, v in parts)
    return {"priority_score": round(score, 2), "priority_level": level_from_score(score)}

# ---------- GARBAGE PILE DETECTION (ONNX YOLO + CV FALLBACK) ----------
def analyze_garbage_pile_cv(file_bytes: bytes) -> dict:
    try:
        from PIL import Image
        import numpy as np

        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        orig_w, orig_h = img.size
        img_small = img.resize((224, 224))
        arr = np.asarray(img_small, dtype=np.float32) / 255.0

        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        overall_std = float(np.std(gray))

        if overall_std < 0.02:
            return {
                "garbage_pile_detected": False,
                "garbage_pile_score": 0.02,
                "severity": "NONE",
                "detections": [],
                "features": {"overall_std": round(overall_std, 4), "note": "Blank or uniform image"}
            }

        gx = np.abs(np.diff(gray, axis=1)).mean()
        gy = np.abs(np.diff(gray, axis=0)).mean()
        edge_density = float(gx + gy)

        blocks = gray.reshape(14, 16, 14, 16).transpose(0, 2, 1, 3).reshape(14 * 14, 16 * 16)
        block_std = float(np.mean(np.std(blocks, axis=1)))

        max_c = np.maximum(np.maximum(r, g), b)
        min_c = np.minimum(np.minimum(r, g), b)
        sat = max_c - min_c

        clean_sky = (b > r + 0.12) & (b > 0.45) & (sat > 0.08)
        clean_grass = (g > r + 0.06) & (g > b + 0.06) & (g > 0.25)
        dark_waste = (gray < 0.32)
        brown_waste = (r > g) & (g > b) & ((r - b) > 0.08) & (r < 0.78)
        gray_waste = (sat < 0.12) & (gray > 0.12) & (gray < 0.75)

        waste_mask = (dark_waste | brown_waste | gray_waste) & (~clean_sky) & (~clean_grass)
        waste_color_ratio = float(np.mean(waste_mask))
        clean_ratio = float(np.mean(clean_sky | clean_grass))

        edge_norm = min(1.0, edge_density / 0.11)
        texture_norm = min(1.0, block_std / 0.22)
        waste_norm = min(1.0, waste_color_ratio / 0.55)
        clean_penalty = 0.25 * clean_ratio

        score = max(0.0, min(1.0, 0.30 * edge_norm + 0.30 * texture_norm + 0.40 * waste_norm - clean_penalty))
        detected = score >= 0.45
        severity = "HIGH" if score >= 0.72 else "MEDIUM" if score >= 0.45 else "LOW" if score >= 0.25 else "NONE"

        detections = []
        if detected:
            label = "garbage_pile"
            if edge_density > 0.07 and waste_color_ratio > 0.25 and not (waste_color_ratio > 0.35 and block_std > 0.14):
                label = "scattered_litter"
            detections.append({
                "class_name": label,
                "confidence": round(score, 4),
                "bbox": [0, 0, orig_w, orig_h]
            })
            if score >= 0.72:
                detections.append({
                    "class_name": "overflowing_waste_area",
                    "confidence": round(min(1.0, score * 0.95), 4),
                    "bbox": [0, 0, orig_w, orig_h]
                })

        return {
            "garbage_pile_detected": detected,
            "garbage_pile_score": round(score, 4),
            "severity": severity,
            "detections": detections,
            "features": {
                "edge_density": round(edge_density, 4),
                "block_std": round(block_std, 4),
                "waste_color_ratio": round(waste_color_ratio, 4),
                "clean_ratio": round(clean_ratio, 4),
                "overall_std": round(overall_std, 4)
            }
        }
    except Exception as e:
        return {
            "garbage_pile_detected": False,
            "garbage_pile_score": 0.0,
            "severity": "UNKNOWN",
            "detections": [],
            "features": {"error": str(e)}
        }


def try_yolo_onnx_detect(file_bytes: bytes, confidence: float = 0.25) -> Optional[list]:
    onnx_path = ML_DIR / "best.onnx"
    if not onnx_path.exists():
        return None
    try:
        import onnxruntime as ort
        import numpy as np
        from PIL import Image

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        sess_options.enable_cpu_mem_arena = False
        sess_options.enable_mem_pattern = False
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"]
        )

        input_meta = session.get_inputs()[0]
        input_name = input_meta.name
        input_shape = input_meta.shape
        imgsz = 416
        if len(input_shape) >= 4 and isinstance(input_shape[2], int):
            imgsz = int(input_shape[2])

        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        orig_w, orig_h = img.size
        img_resized = img.resize((imgsz, imgsz))
        arr = np.asarray(img_resized, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]

        outputs = session.run(None, {input_name: arr})
        pred = outputs[0][0]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T

        boxes = []
        scores = []
        for row in pred:
            cx, cy, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            cls_scores = row[4:]
            cls_id = int(np.argmax(cls_scores))
            conf = float(cls_scores[cls_id])
            if conf >= confidence:
                x1 = (cx - w / 2) * (orig_w / imgsz)
                y1 = (cy - h / 2) * (orig_h / imgsz)
                x2 = (cx + w / 2) * (orig_w / imgsz)
                y2 = (cy + h / 2) * (orig_h / imgsz)
                boxes.append([x1, y1, x2, y2])
                scores.append((cls_id, conf))

        if not boxes:
            return []

        boxes_np = np.array(boxes)
        order = np.argsort([s[1] for s in scores])[::-1]
        keep = []
        while len(order) > 0:
            i = order[0]
            keep.append(i)
            if len(order) == 1:
                break
            xx1 = np.maximum(boxes_np[i][0], boxes_np[order[1:], 0])
            yy1 = np.maximum(boxes_np[i][1], boxes_np[order[1:], 1])
            xx2 = np.minimum(boxes_np[i][2], boxes_np[order[1:], 2])
            yy2 = np.minimum(boxes_np[i][3], boxes_np[order[1:], 3])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            area_i = (boxes_np[i][2] - boxes_np[i][0]) * (boxes_np[i][3] - boxes_np[i][1])
            area_o = (boxes_np[order[1:], 2] - boxes_np[order[1:], 0]) * (boxes_np[order[1:], 3] - boxes_np[order[1:], 1])
            iou = inter / (area_i + area_o - inter + 1e-6)
            order = order[1:][iou < 0.45]

        detections = []
        for i in keep:
            cls_id, conf = scores[i]
            detections.append({
                "class_name": f"waste_class_{cls_id}",
                "confidence": round(conf, 4),
                "bbox": [round(float(x), 2) for x in boxes[i]]
            })
        return detections
    except Exception as e:
        print(f"ONNX detection skipped/error: {e}")
        return None


@app.post("/ml/detection/predict")
async def detect_waste_image(
    file: UploadFile = File(...),
    complaint_id: Optional[int] = Form(None),
    confidence: float = Form(0.25)
):
    content = await file.read()
    exif_lat, exif_lon, taken_at = extract_exif_metadata(content)

    used_model = "cv_garbage_pile_analyzer"
    detections = try_yolo_onnx_detect(content, confidence)

    if detections is not None and len(detections) > 0:
        used_model = "YOLO11n_best.onnx"
        garbage_pile_detected = True
        pile_score = max(d["confidence"] for d in detections)
        severity = "HIGH" if pile_score >= 0.7 else "MEDIUM"
        features = {}
    else:
        cv_res = analyze_garbage_pile_cv(content)
        detections = cv_res["detections"]
        garbage_pile_detected = cv_res["garbage_pile_detected"]
        pile_score = cv_res["garbage_pile_score"]
        severity = cv_res["severity"]
        features = cv_res["features"]

    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", file.filename or "detect.jpg")
    saved_path = UPLOAD_DIR / f"{int(datetime.utcnow().timestamp())}_{safe_name}"
    saved_path.write_bytes(content)

    db = SessionLocal()
    try:
        if detections:
            for d in detections:
                db.add(ImageDetection(
                    complaint_id=complaint_id,
                    class_name=d["class_name"],
                    confidence=d.get("confidence"),
                    bbox_json=json.dumps(d.get("bbox", [])),
                    image_url=f"/uploads/{saved_path.name}"
                ))
        else:
            db.add(ImageDetection(
                complaint_id=complaint_id,
                class_name="no_garbage_detected",
                confidence=round(pile_score, 4),
                bbox_json="[]",
                image_url=f"/uploads/{saved_path.name}"
            ))
        db.commit()
    finally:
        db.close()

    await manager.broadcast({
        "type": "image_detection",
        "complaint_id": complaint_id,
        "garbage_pile_detected": garbage_pile_detected,
        "score": pile_score
    })

    return {
        "garbage_pile_detected": garbage_pile_detected,
        "garbage_pile_score": round(float(pile_score), 4),
        "severity": severity,
        "detections": detections,
        "features": features,
        "image_url": f"/uploads/{saved_path.name}",
        "exif_latitude": exif_lat,
        "exif_longitude": exif_lon,
        "photo_taken_at": taken_at,
        "model_used": used_model,
        "data_provenance": "experimental_prototype"
    }
@app.get("/ml/detections")
def get_detections(complaint_id: Optional[int] = None, db: Session = Depends(get_db)):
    q = db.query(ImageDetection)
    if complaint_id is not None: q = q.filter(ImageDetection.complaint_id == complaint_id)
    return [{"id": d.id, "complaint_id": d.complaint_id, "class_name": d.class_name, "confidence": d.confidence,
             "bbox_json": d.bbox_json, "image_url": d.image_url, "created_at": d.created_at} for d in q.order_by(ImageDetection.created_at.desc()).all()]

# ---------- ROUTE OPTIMIZATION ----------
@app.post("/routes/optimize", response_model=List[RouteOut])
async def optimize_routes(req: OptimizeRouteRequest, db: Session = Depends(get_db)):
    ensure_demo_vehicles(db)
    blocked = db.query(BlockedRoad).filter(BlockedRoad.active == True).all()
    if req.blocked_lat is not None and req.blocked_lon is not None:
        blocked.append(BlockedRoad(latitude=req.blocked_lat, longitude=req.blocked_lon, radius_km=req.blocked_radius_km, active=True))
    def is_blocked(lat, lon):
        return any(haversine_km(lat, lon, br.latitude, br.longitude) <= (br.radius_km or 0.5) for br in blocked)
    cands = db.query(Bin).filter(Bin.fill_level >= req.min_fill_level).all()
    if not cands: cands = db.query(Bin).order_by(Bin.fill_level.desc()).limit(req.max_bins).all()
    cands = [b for b in cands if not is_blocked(b.latitude, b.longitude)]
    cands.sort(key=lambda b: (priority_rank(b.priority_level), b.fill_level or 0, b.priority_score or 0), reverse=True)
    cands = cands[:req.max_bins]
    if not cands: raise HTTPException(status_code=400, detail="No accessible bins to route")
    vq = db.query(Vehicle).filter(Vehicle.status.in_(["available", "on_route"]))
    if req.vehicle_ids: vq = vq.filter(Vehicle.id.in_(req.vehicle_ids))
    vehicles = vq.all()
    if not vehicles: raise HTTPException(status_code=400, detail="No available vehicles")
    for old in db.query(Route).filter(Route.status == "planned").all(): old.status = "archived"
    db.commit()
    remaining = list(cands); created = []
    for v in vehicles:
        if not remaining: break
        cap = float(v.capacity_kg or 1000.0); load = float(v.current_load_kg or 0.0); assigned = []
        for b in list(remaining):
            bl = estimate_bin_load_kg(b)
            if load + bl <= cap or not assigned:
                assigned.append(b); load += bl; remaining.remove(b)
            if len(assigned) >= 12: break
        if not assigned: continue
        vlat, vlon = (v.latitude if v.latitude is not None else 19.076), (v.longitude if v.longitude is not None else 72.8777)
        ordered = optimize_stop_order(vlat, vlon, assigned, req.use_osrm)
        route = Route(vehicle_id=v.id, status="planned", total_load_kg=load)
        db.add(route); db.flush()
        clat, clon, tdist, ttime = vlat, vlon, 0.0, 0.0
        for idx, b in enumerate(ordered, start=1):
            leg = road_distance_km(clat, clon, b.latitude, b.longitude, req.use_osrm)
            lt = (leg/25.0)*60.0 + 2.0; tdist += leg; ttime += lt
            db.add(RouteStop(route_id=route.id, bin_id=b.id, stop_order=idx,
                priority_level=b.priority_level or level_from_score(float(b.fill_level or 0)),
                estimated_arrival_min=round(ttime, 1), distance_from_prev_km=round(leg, 3), status="pending"))
            clat, clon = b.latitude, b.longitude
        route.total_distance_km = round(tdist, 2); route.estimated_time_min = round(ttime, 1)
        v.status = "on_route"; db.commit(); db.refresh(route)
        created.append(serialize_route(route, db))
    await manager.broadcast({"type": "route_optimized", "routes": [r.route_id for r in created], "bins_routed": sum(r.stops_count for r in created)})
    return created

@app.get("/routes", response_model=List[RouteOut])
def get_routes(status: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(Route)
    if status: q = q.filter(Route.status == status)
    return [serialize_route(r, db) for r in q.order_by(Route.id.desc()).all()]

@app.get("/routes/{vehicle_id}", response_model=RouteOut)
def get_vehicle_route(vehicle_id: int, db: Session = Depends(get_db)):
    r = db.query(Route).filter(Route.vehicle_id == vehicle_id).order_by(Route.id.desc()).first()
    if not r: raise HTTPException(status_code=404, detail="No route found")
    return serialize_route(r, db)

@app.patch("/routes/stops/{stop_id}/complete")
async def complete_stop(stop_id: int, db: Session = Depends(get_db)):
    st = db.query(RouteStop).filter(RouteStop.id == stop_id).first()
    if not st: raise HTTPException(status_code=404, detail="Stop not found")
    st.status = "completed"
    b = db.query(Bin).filter(Bin.id == st.bin_id).first()
    if b: b.fill_level = 0
    db.commit()
    await manager.broadcast({"type": "route_stop_completed", "stop_id": stop_id, "bin_id": st.bin_id})
    return {"message": "Stop completed", "stop_id": stop_id, "bin_id": st.bin_id}

@app.post("/routes/recalculate")
async def recalculate_routes(req: RecalculateRouteRequest, db: Session = Depends(get_db)):
    reassigned = 0
    if req.vehicle_id:
        v = db.query(Vehicle).filter(Vehicle.id == req.vehicle_id).first()
        if v:
            v.status = "breakdown" if req.reason == "breakdown" else "available"
            db.commit()
        old_route = db.query(Route).filter(Route.vehicle_id == req.vehicle_id, Route.status == "planned").order_by(Route.id.desc()).first()
        if old_route and req.reason == "breakdown":
            pending = [s for s in old_route.stops if s.status == "pending"]
            other = db.query(Vehicle).filter(Vehicle.id != req.vehicle_id, Vehicle.status == "available").first()
            if other and pending:
                bins_list = [db.query(Bin).filter(Bin.id == s.bin_id).first() for s in pending]
                bins_list = [b for b in bins_list if b]
                nr = Route(vehicle_id=other.id, status="planned", total_load_kg=sum(estimate_bin_load_kg(b) for b in bins_list))
                db.add(nr); db.flush()
                ordered = optimize_stop_order(other.latitude or 19.076, other.longitude or 72.8777, bins_list)
                clat, clon, td, tt = (other.latitude or 19.076), (other.longitude or 72.8777), 0.0, 0.0
                for idx, b in enumerate(ordered, start=1):
                    leg = road_distance_km(clat, clon, b.latitude, b.longitude)
                    tt += (leg/25.0)*60.0 + 2.0; td += leg
                    db.add(RouteStop(route_id=nr.id, bin_id=b.id, stop_order=idx, priority_level=b.priority_level,
                                     estimated_arrival_min=round(tt, 1), distance_from_prev_km=round(leg, 3), status="pending"))
                    clat, clon = b.latitude, b.longitude
                nr.total_distance_km = round(td, 2); nr.estimated_time_min = round(tt, 1)
                for s in pending: s.status = "reassigned"
                old_route.status = "cancelled_breakdown"; other.status = "on_route"
                reassigned = len(pending); db.commit()
                await manager.broadcast({"type": "route_recalculated", "reason": "breakdown", "reassigned_stops": reassigned, "new_route_id": nr.id})
                return {"message": "Route recalculated after breakdown", "reassigned_stops": reassigned, "new_route_id": nr.id}
    if req.blocked_road_id:
        br = db.query(BlockedRoad).filter(BlockedRoad.id == req.blocked_road_id).first()
        if br: br.active = True; db.commit()
    await manager.broadcast({"type": "route_recalculated", "reason": req.reason})
    return {"message": f"Recalculation triggered ({req.reason})", "reassigned_stops": reassigned}

@app.post("/routes/compare", response_model=RouteCompareOut)
def compare_routes(req: OptimizeRouteRequest, db: Session = Depends(get_db)):
    cands = db.query(Bin).filter(Bin.fill_level >= req.min_fill_level).order_by(Bin.id.asc()).limit(req.max_bins).all()
    if not cands: cands = db.query(Bin).order_by(Bin.fill_level.desc()).limit(min(15, req.max_bins)).all()
    if not cands: raise HTTPException(status_code=400, detail="No bins available")
    slat, slon = 19.076, 72.8777
    fixed_order = sorted(cands, key=lambda b: b.id)
    clat, clon, fdist = slat, slon, 0.0
    for b in fixed_order:
        fdist += haversine_km(clat, clon, b.latitude, b.longitude)*1.25; clat, clon = b.latitude, b.longitude
    opt_order = optimize_stop_order(slat, slon, cands, req.use_osrm)
    clat, clon, odist = slat, slon, 0.0
    for b in opt_order:
        odist += haversine_km(clat, clon, b.latitude, b.longitude)*1.25; clat, clon = b.latitude, b.longitude
    ftime = (fdist/25.0)*60.0 + 2.0*len(cands); otime = (odist/25.0)*60.0 + 2.0*len(cands)
    sd = max(0.0, fdist-odist); sp = (sd/fdist*100.0) if fdist > 0 else 0.0
    fl = sd*0.25
    return RouteCompareOut(bins_served=len(cands), fixed_route_distance_km=round(fdist, 2), optimized_route_distance_km=round(odist, 2),
        distance_saved_km=round(sd, 2), distance_saved_percent=round(sp, 2), fixed_time_min=round(ftime, 1),
        optimized_time_min=round(otime, 1), time_saved_min=round(max(0.0, ftime-otime), 1),
        fuel_saved_liters=round(fl, 2), cost_saved_inr=round(fl*90.0, 2), co2_saved_kg=round(fl*2.68, 2))

# ---------- GIS & BLOCKED ROADS ----------
@app.post("/gis/blocked-roads")
def add_blocked_road(br: BlockedRoadCreate, db: Session = Depends(get_db)):
    row = BlockedRoad(**br.model_dump()); db.add(row); db.commit(); db.refresh(row)
    return {"id": row.id, "label": row.label, "latitude": row.latitude, "longitude": row.longitude, "radius_km": row.radius_km, "reason": row.reason, "active": row.active}

@app.get("/gis/blocked-roads")
def list_blocked_roads(db: Session = Depends(get_db)):
    rows = db.query(BlockedRoad).filter(BlockedRoad.active == True).all()
    return [{"id": r.id, "label": r.label, "latitude": r.latitude, "longitude": r.longitude, "radius_km": r.radius_km, "reason": r.reason} for r in rows]

@app.delete("/gis/blocked-roads/{road_id}")
def delete_blocked_road(road_id: int, db: Session = Depends(get_db)):
    r = db.query(BlockedRoad).filter(BlockedRoad.id == road_id).first()
    if not r: raise HTTPException(status_code=404, detail="Blocked road not found")
    r.active = False; db.commit()
    return {"message": "Blocked road deactivated", "id": road_id}

@app.post("/gis/sync-geom")
def sync_geom(db: Session = Depends(get_db)):
    try:
        db.execute(text("UPDATE bins SET geom = ST_SetSRID(ST_MakePoint(longitude, latitude), 4326)::geography WHERE geom IS NULL"))
        db.execute(text("UPDATE vehicles SET geom = ST_SetSRID(ST_MakePoint(longitude, latitude), 4326)::geography WHERE geom IS NULL AND latitude IS NOT NULL"))
        db.commit(); return {"message": "PostGIS geom synced"}
    except Exception as e:
        db.rollback(); return {"message": "PostGIS sync skipped", "detail": str(e)}

@app.get("/gis/nearby-bins")
def nearby_bins(latitude: float = Query(19.076), longitude: float = Query(72.8777), radius_km: float = Query(2.0), db: Session = Depends(get_db)):
    try:
        sql = text("SELECT id, location, latitude, longitude, fill_level, priority_level FROM bins WHERE geom IS NOT NULL AND ST_DWithin(geom, ST_SetSRID(ST_MakePoint(:lon, :lat), 4326)::geography, :r)")
        rows = db.execute(sql, {"lat": latitude, "lon": longitude, "r": radius_km*1000.0}).fetchall()
        if rows:
            return [{"id": r[0], "location": r[1], "latitude": r[2], "longitude": r[3], "fill_level": r[4], "priority_level": r[5]} for r in rows]
    except Exception:
        db.rollback()
    res = []
    for b in db.query(Bin).all():
        d = haversine_km(latitude, longitude, b.latitude, b.longitude)
        if d <= radius_km:
            res.append({"id": b.id, "location": b.location, "latitude": b.latitude, "longitude": b.longitude,
                        "fill_level": b.fill_level, "priority_level": b.priority_level, "distance_km": round(d, 3)})
    res.sort(key=lambda x: x["distance_km"]); return res

@app.get("/gis/hotspots")
def gis_hotspots(db: Session = Depends(get_db)):
    critical = db.query(Bin).filter(Bin.fill_level >= 80).all()
    hotspots = [{"bin_id": b.id, "location": b.location, "latitude": b.latitude, "longitude": b.longitude,
                "fill_level": b.fill_level, "priority_level": b.priority_level, "priority_score": b.priority_score} for b in critical]
    pending = db.query(Complaint).filter(Complaint.status == "pending").all()
    comp_out = [{"complaint_id": c.id, "category": c.category, "latitude": c.latitude, "longitude": c.longitude, "area_verified": c.area_verified} for c in pending]
    return {"critical_bin_count": len(hotspots), "critical_bins": hotspots[:50], "pending_complaints": comp_out[:50]}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)