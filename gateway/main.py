from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from pydantic import BaseModel, Field
import httpx
import os
import json

app = FastAPI()

# Configuration
ML_SERVICE_URL = os.getenv("ML_SERVICE_URL", "http://ml_service:5000/predict") # Note: use service name 'ml_service' for Docker

# --- DATA MODEL ---
class SensorData(BaseModel):
    device_id: str = "esp32_01"
    heart_rate: int = Field(..., ge=30, le=250, description="BPM")
    spo2: int = Field(..., ge=50, le=100, description="Oxygen Saturation %")
    skin_temperature: float = Field(..., ge=20.0, le=45.0, description="Celsius")
    gsr: float = Field(..., ge=0, description="Galvanic Skin Response")

# Connection Manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except:
                pass

manager = ConnectionManager()

@app.post("/metrics")
async def receive_metrics(data: SensorData):
    # Log the parsed data
    print(f"Received: HR={data.heart_rate}, SpO2={data.spo2}, Temp={data.skin_temperature}, GSR={data.gsr}")

    # 1. Send to ML Service
    prediction = {}
    async with httpx.AsyncClient() as client:
        try:
            # We pass the full data object to the ML service
            response = await client.post(ML_SERVICE_URL, json=data.dict())
            if response.status_code == 200:
                prediction = response.json()
            else:
                print(f"ML Service Error: {response.text}")
                prediction = {"error": "ML Prediction Failed", "glucose_level": 0}
        except Exception as e:
            print(f"ML Service Connection Error: {e}")
            prediction = {"error": "ML Service Unavailable", "glucose_level": 0}

    # 2. Broadcast to Web/Mobile Clients
    payload = {
        "sensor_data": data.dict(),
        "ml_analysis": prediction
    }
    
    # Broadcast asynchronously
    await manager.broadcast(payload)
    
    return {"status": "success"}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)