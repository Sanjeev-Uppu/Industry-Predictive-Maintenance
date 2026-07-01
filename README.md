# Predictive Maintenance Demo

## Install
pip install -r requirements.txt

## Train
python train.py

## Predict
python predict.py

## Backend Integration

from predict import predict

data={
    "NOx":60,
    "SOx":30,
    "Temperature":70,
    "Vibration":1.5,
    "Pressure":3.8,
    "DaysSinceMaintenance":35
}

result=predict(data)
print(result)
