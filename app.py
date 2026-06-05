from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(
open("traffic_model.pkl","rb")
)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    avg_speed = float(request.form["avg_speed"])
    vehicle_count = float(request.form["vehicle_count"])
    sensor_density = float(request.form["sensor_density"])
    signal_delay = float(request.form["signal_delay"])
    road_occupancy = float(request.form["road_occupancy"])

    weather = int(request.form["weather"])
    time_day = int(request.form["time_day"])

    prediction = model.predict(
    [[
    avg_speed,
    vehicle_count,
    sensor_density,
    signal_delay,
    road_occupancy,
    weather,
    time_day
    ]]
    )[0]

    result = "Congested 🚦" if prediction == 1 else "Not Congested ✅"

    return render_template(
    "result.html",
    result=result
    )

if __name__ == "__main__":
    app.run(debug=True)