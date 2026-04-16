import numpy as np
from flask import Flask, render_template, request
import pickle

# Load model
with open("MLR_Model.pkl", "rb") as f:
    model = pickle.load(f)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values from form
        inputs = [float(x) for x in request.form.values()]
        
        final_input = [np.array(inputs)]
        
        prediction = model.predict(final_input)[0]

        return render_template("index.html", prediction_text=f"Car Price = {round(prediction,2)}")

    except Exception as e:
        return str(e)

if __name__ == "__main__":
    app.run(debug=True)