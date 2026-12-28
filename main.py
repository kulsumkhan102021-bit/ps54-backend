import os
import io
import csv
import re
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Depends, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, Column, Integer, Float, String, ForeignKey, DateTime, Text, func
from sqlalchemy.orm import DeclarativeBase, sessionmaker, Session, relationship
from pydantic import BaseModel
from datetime import datetime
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

class Base(DeclarativeBase):
    pass

# ---------- TABLES ----------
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

# ---------- SCHEMAS ----------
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

class ComplaintOut(ComplaintCreate):
    id: int
    status: str
    created_at: datetime
    model_config = {"from_attributes": True}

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

# Bins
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

# Sensor readings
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

# Complaints
@app.post("/complaints", response_model=ComplaintOut)
async def create_complaint(complaint: ComplaintCreate, db: Session = Depends(get_db)):
    db_complaint = Complaint(**complaint.model_dump())
    db.add(db_complaint)
    db.commit()
    db.refresh(db_complaint)
    await manager.broadcast({
        "type": "new_complaint",
        "complaint_id": db_complaint.id,
        "category": db_complaint.category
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

# Vehicles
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

# Collection Records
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

# Fuel Analytics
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

# Dashboard KPIs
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

# Weather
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

# ---------- ML CSV UPLOAD ENDPOINTS ----------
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
            # Generate deterministic Mumbai-area map coordinates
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

        # Find priority score column dynamically
        score = None
        for k, v in row.items():
            if not k:
                continue
            kl = k.lower()
            if "priority_score" in kl or (kl == "score" or kl.endswith("_score")):
                score = parse_float(v)
                if score is not None:
                    break
        if score is not None:
            db_bin.priority_score = score
        else:
            db_bin.priority_score = float(fill)

        # Find overflow probability column dynamically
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
    return {
        "message": "Bin priorities uploaded successfully",
        "bins_updated": created_or_updated,
    }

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

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)