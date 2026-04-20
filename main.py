from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel

app = FastAPI()

# Load the saved model pipeline
model = joblib.load('crop_yield_model.pkl')

# Define the input structure
class PredictionInput(BaseModel):
    Region: str
    Soil_Type: str
    Crop: str
    Rainfall_mm: float
    Temperature_Celsius: float
    Fertilizer_Used: bool
    Irrigation_Used: bool
    Weather_Condition: str
    Days_to_Harvest: int

@app.get("/")
def home():
    return {"message": "Crop Yield Prediction API is live!"}

@app.post("/predict")
def predict(data: PredictionInput):
    # Convert input data to DataFrame for the model
    input_df = pd.DataFrame([data.dict()])
    
    # Make prediction
    prediction = model.predict(input_df)
    
    return {"predicted_yield": float(prediction[0])}