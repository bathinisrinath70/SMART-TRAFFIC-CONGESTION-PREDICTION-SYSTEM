import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("Smart_Traffic_IoT.csv")

# Encode categorical columns
le_weather = LabelEncoder()
le_time = LabelEncoder()

df["weather_condition"] = le_weather.fit_transform(df["weather_condition"])
df["time_of_day"] = le_time.fit_transform(df["time_of_day"])

# Features
X = df[
[
"avg_speed",
"vehicle_count",
"sensor_density",
"signal_delay",
"road_occupancy",
"weather_condition",
"time_of_day"
]
]

# Target
y = df["is_congested"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
X,
y,
test_size=0.2,
random_state=42
)

# Model
model = RandomForestClassifier(
n_estimators=100,
random_state=42
)

model.fit(X_train,y_train)

# Accuracy
pred = model.predict(X_test)

print(
"Accuracy:",
accuracy_score(y_test,pred)*100
)

# Save Model
pickle.dump(
model,
open("traffic_model.pkl","wb")
)

print("Model Saved Successfully")