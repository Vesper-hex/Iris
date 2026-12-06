import os
import joblib
import datetime
from fastapi import FastAPI, HTTPException, Security, Depends
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker, Session

# --- Database Setup ---
DATABASE_URL = "sqlite:///./predictions.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class PredictionLog(Base):
    __tablename__ = "prediction_logs"
    id = Column(Integer, primary_key=True, index=True)
    sepal_length = Column(Float)
    sepal_width = Column(Float)
    petal_length = Column(Float)
    petal_width = Column(Float)
    species = Column(String, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

Base.metadata.create_all(bind=engine)

# --- FastAPI App & Model ---
app = FastAPI()
model = joblib.load("model.joblib")

# --- Metrics Counters ---
TOTAL_PREDICTIONS = 0
TOTAL_ERRORS = 0

# --- Security Setup ---
API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)
SECRET_KEY = os.getenv("MY_API_KEY", "my-secret-key")

def verify_api_key(api_key: str = Security(api_key_header)):
    global TOTAL_ERRORS
    if api_key != SECRET_KEY:
        TOTAL_ERRORS += 1
        raise HTTPException(status_code=403, detail="Invalid or missing API Key")
    return api_key

# --- Database Dependency ---
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# --- Schemas ---
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class IrisOutput(BaseModel):
    species: str

class_names = ["setosa", "versicolor", "virginica"]

# --- Endpoints ---
@app.get("/health")
def health():
    return {"status": "ok"}

# NEW: The Metrics Endpoint
@app.get("/metrics")
def metrics():
    return {
        "total_predictions": TOTAL_PREDICTIONS,
        "total_errors": TOTAL_ERRORS
    }

@app.post("/predict", response_model=IrisOutput)
def predict(data: IrisInput, api_key: str = Security(verify_api_key), db: Session = Depends(get_db)):
    global TOTAL_PREDICTIONS
    
    features = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width,
    ]]
    prediction = model.predict(features)[0]
    species = class_names[prediction]
    
    db_log = PredictionLog(
        sepal_length=data.sepal_length,
        sepal_width=data.sepal_width,
        petal_length=data.petal_length,
        petal_width=data.petal_width,
        species=species
    )
    db.add(db_log)
    db.commit()
    
    # Increment metric
    TOTAL_PREDICTIONS += 1
    
    return IrisOutput(species=species)
