from flask import Flask, request, jsonify
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load trained ML model
model = pickle.load(open("crop_model.pkl", "rb"))

# Load your fertilizer dataset
fert_df = pd.read_csv(r"Fertilizer Prediction.csv")  # Replace with your CSV path

@app.route("/predict_crop", methods=["POST"])
def predict_crop():
    data = request.json
    
    # Prepare features for crop prediction
    features = np.array([[ 
        data['N'], 
        data['P'], 
        data['K'], 
        data['temperature'], 
        data['humidity'], 
        data['ph'], 
        data['rainfall']
    ]])
    
    # Predict crop
    crop = model.predict(features)[0]
    
    # Get fertilizer recommendation from dataset
    fert_data = fert_df[fert_df['crop'] == crop]
    
    if not fert_data.empty:
        fertilizer = fert_data['fertilizer'].values[0]
    else:
        fertilizer = "No data available"
    
    return jsonify({
        "crop": crop,
        "fertilizer": fertilizer
    })

if __name__ == "__main__":
    from waitress import serve
    serve(app, host="0.0.0.0", port=5001)