from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import tensorflow as tf
from huggingface_hub import hf_hub_download

app = FastAPI()

# Configuration
REPO_ID = "moelansari/glucose-monitor-tflite"
FILENAME = "glucose_prediction_model.tflite"

# --- 1. SET THESE VALUES FROM YOUR TRAINING OUTPUT ---
# Look at your 'model_settings.h' or print(scaler.mean_) in your training script
# Order: [heart_rate, skin_temp, gsr, age, weight]
# EXAMPLE VALUES BELOW - YOU MUST REPLACE THEM!
SCALER_MEANS = np.array([80.5, 36.5, 1200.0, 30.0, 75.0], dtype=np.float32)
SCALER_STDS  = np.array([10.2, 0.5,  300.0,  5.0,  10.0], dtype=np.float32)

# --- 2. USER CONSTANTS (Since ESP32 doesn't send them) ---
USER_AGE = 25.0
USER_WEIGHT = 70.0

# Global variables
interpreter = None
input_details = None
output_details = None

@app.on_event("startup")
def load_model():
    global interpreter, input_details, output_details
    model_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print("Model Loaded.")

class SensorData(BaseModel):
    device_id: str
    heart_rate: int
    spo2: int
    skin_temperature: float
    gsr: float

@app.post("/predict")
def predict(data: SensorData):
    # 1. Create Raw Input Array (Order matters!)
    # Model expects: [heart_rate, skin_temp, gsr, age, weight]
    # Note: We ignore 'spo2' because your model wasn't trained on it.
    raw_input = np.array([
        data.heart_rate,
        data.skin_temperature,
        data.gsr,
        USER_AGE,
        USER_WEIGHT
    ], dtype=np.float32)

    # 2. Apply Scaling (Standardization)
    # Formula: (X - Mean) / Std
    scaled_input = (raw_input - SCALER_MEANS) / SCALER_STDS
    
    # Reshape for TFLite [1, 5]
    input_tensor = np.expand_dims(scaled_input, axis=0)

    # 3. Inference
    interpreter.set_tensor(input_details[0]['index'], input_tensor)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])
    
    val = float(output_data[0][0])

    return {
        "glucose_level": round(val, 2),
        "source": "tflite-cpu",
        "note": "Used hardcoded Age/Weight"
    }