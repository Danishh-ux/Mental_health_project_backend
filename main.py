from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import joblib

app = FastAPI()

# joblib handles opening and reading the file for you!
model = joblib.load("C:\\Users\\Hp 840 G5\\Documents\\AI project\\AI_Project\\mental_health_model.pkl")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True
    
)
    
class MentalHealthInput(BaseModel):
    
    Age: int
    work_interfere_ordered: int
    us_resident: int
    benefits_num: int
    wellness_program_num: int
    seek_help_num: int
    anonymity_num: int
    leave_ordered: int
    no_employees_ordered: float
    family_history_num: int
    self_employed_num: int
    gender_numeric: int
    care_options_numeric: int
    phys_health_consequence_num: int

@app.post("/predict")
def predict_mental_health(data: MentalHealthInput):
    # Breaking the array into multiple lines just makes it easier to read!
    input_features = np.array([[
        data.Age, 
        data.work_interfere_ordered, 
        data.us_resident, 
        data.benefits_num, 
        data.wellness_program_num, 
        data.seek_help_num, 
        data.anonymity_num, 
        data.leave_ordered, 
        data.no_employees_ordered,
        data.family_history_num, 
        data.self_employed_num, 
        data.gender_numeric, 
        data.care_options_numeric, 
        data.phys_health_consequence_num
    ]])
    
    prediction = model.predict(input_features)
    result = int(prediction[0])
    return {"needs_treatment": result}