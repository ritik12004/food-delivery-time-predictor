from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Model load karein
model = joblib.load('delivery_model.pkl')

# Mapping Dictionaries (Inhe wahi rakhein jo aapne training mein use kiye the)
weather_map = {'Clear': 0, 'Foggy': 1, 'Rainy': 2, 'Snowy': 3, 'Windy': 4}
traffic_map = {'Low': 0, 'Medium': 1, 'High': 2}
time_map = {'Morning': 0, 'Afternoon': 1, 'Evening': 2, 'Night': 3}
vehicle_map = {'Bike': 0, 'Scooter': 1, 'Car': 2}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # 1. Form se data lena aur use Numeric mein badalna
            # Agar aapke model ne LabelEncoder use kiya hai toh ye logic kaam karega:
            data = {
                'Distance_km': float(request.form['distance']),
                'Weather': weather_map[request.form['weather']],
                'Traffic_Level': traffic_map[request.form['traffic']],
                'Time_of_Day': time_map[request.form['time']],
                'Vehicle_Type': vehicle_map[request.form['vehicle']],
                'Preparation_Time_min': float(request.form['prep_time']),
                'Courier_Experience_yrs': float(request.form['experience'])
            }
            
            df = pd.DataFrame([data])
            
            # 2. Sahi Column Order
            column_order = [
                'Distance_km', 'Weather', 'Traffic_Level', 'Time_of_Day', 
                'Vehicle_Type', 'Preparation_Time_min', 'Courier_Experience_yrs'
            ]
            df = df[column_order]

            # 3. Prediction
            prediction = model.predict(df)
            output = round(prediction[0], 2)
            
            return render_template('index.html', 
                                 prediction_text=f'Estimated Delivery Time: {output} Minutes')
        
        except Exception as e:
            return render_template('index.html', 
                                 prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)