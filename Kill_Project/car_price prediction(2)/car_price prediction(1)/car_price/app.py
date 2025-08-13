import pandas as pd
from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load the trained model
try:
    model = joblib.load("car_price_model.pkl")
except FileNotFoundError:
    raise Exception("Model file not found. Ensure 'car_price_model.pkl' exists in the project directory.")

# Home page route
@app.route("/")
def home():
    return render_template("index.html")

# Prediction result page route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Collect input values from the form
        make = request.form["make"]
        model_name = request.form["model"]
        year = int(request.form["year"])
        mileage = float(request.form["mileage"])
        city = request.form["city"]
        state = request.form["state"]

        # Compute Car_Age
        car_age = 2024 - year

        # Create input dataframe for prediction
        input_data = pd.DataFrame({
            "Mileage": [mileage],
            "Car_Age": [car_age],
            "City": [city],
            "State": [state],
            "Make": [make],
            "Model": [model_name],
        })

        # Predict using the trained model
        prediction = model.predict(input_data)

        # Render the result page with the predicted price
        return render_template("result.html", prediction=round(prediction[0], 2))

    except Exception as e:
        print("Error:", e)
        return render_template("result.html", prediction="Error processing your request")

# Run the Flask app
if __name__ == "__main__":
    app.run(debug=True)
