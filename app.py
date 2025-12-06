from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# load model if exists
MODEL_PATH = os.path.join('models', 'rf_model.joblib')
model = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return render_template('index.html', error="Model not found. Please train model and place 'rf_model.joblib' in the models/ folder.")
    try:
        temp = float(request.form['temp'])
        humidity = float(request.form['humidity'])
        wind = float(request.form['wind'])
        month = float(request.form['month'])
        day = float(request.form['day'])
    except Exception as e:
        return render_template('index.html', error="Invalid input: " + str(e))

    sample = np.array([[temp, humidity, wind, month, day]])
    pred = model.predict(sample)[0]

    return render_template('index.html',
                           temp_pred=round(pred[0],2),
                           rain_pred=round(pred[1],2))
    
if __name__ == '__main__':
    app.run(debug=True)
