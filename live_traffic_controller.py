
import json
import time
from pathlib import Path
from collections import deque

import joblib
import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt

from tensorflow.keras.models import load_model

from dynamic_signal_optimization import optimize_signals


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "output" / "congestion_prediction"

OUTPUT_DIR = BASE_DIR / "output" / "congestion_prediction"

PREDICTION_FILE = OUTPUT_DIR / "predicted_traffic_results.csv"

MAE_FILE = OUTPUT_DIR / "predicted_traffic_results.csv"

SIGNAL_DIR = BASE_DIR / "output" / "signal_optimization"

SIGNAL_CSV = SIGNAL_DIR / "dynamic_signal_timings.csv"

SIGNAL_JSON = SIGNAL_DIR / "dynamic_signal_timings.json"


# =========================================================
# 2. MQTT CONFIGURATION
# =========================================================

BROKER = "localhost"
PORT = 1883

SENSOR_TOPIC = "traffic/+/sensor"
SIGNAL_TOPIC = "traffic/signal"

CLIENT_ID = "live_traffic_controller"


# =========================================================
# 3. LSTM CONFIGURATION
# =========================================================

ROAD_NAMES = [
    "ROAD_1",
    "ROAD_2",
    "ROAD_3",
    "ROAD_4"
]

FEATURES = [
    "car_count",
    "motorcycle_count",
    "bus_count",
    "truck_count"
]

SEQUENCE_LENGTH = 10


# =========================================================
# 4. CREATE OUTPUT DIRECTORIES
# =========================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SIGNAL_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 5. LOAD EXISTING MODELS AND SCALERS
# =========================================================

models = {}
feature_scalers = {}
target_scalers = {}

print("\n==============================================")
print(" LIVE LSTM TRAFFIC PREDICTION CONTROLLER")
print("==============================================")

print("\nLoading existing trained LSTM models...")


for road in ROAD_NAMES:

    model_file = MODEL_DIR / f"{road}_lstm.keras"

    feature_scaler_file = (
        MODEL_DIR / f"{road}_feature_scaler.pkl"
    )

    target_scaler_file = (
        MODEL_DIR / f"{road}_target_scaler.pkl"
    )

    if not model_file.exists():
        raise FileNotFoundError(model_file)

    if not feature_scaler_file.exists():
        raise FileNotFoundError(feature_scaler_file)

    if not target_scaler_file.exists():
        raise FileNotFoundError(target_scaler_file)

    models[road] = load_model(
        model_file,
        compile=False
    )

    feature_scalers[road] = joblib.load(
        feature_scaler_file
    )

    target_scalers[road] = joblib.load(
        target_scaler_file
    )

    print(f"{road}: Model and scalers loaded successfully.")


# =========================================================
# 6. LOAD HISTORICAL MAE VALUES
# =========================================================

if not MAE_FILE.exists():
    raise FileNotFoundError(
        f"Historical prediction file not found: {MAE_FILE}"
    )

historical_results = pd.read_csv(MAE_FILE)

required_mae_columns = ["Road", "MAE"]

for column in required_mae_columns:

    if column not in historical_results.columns:
        raise ValueError(
            f"Missing historical column: {column}"
        )

mae_values = {}

for _, row in historical_results.iterrows():

    mae_values[row["Road"]] = float(row["MAE"])


# =========================================================
# 7. LIVE SENSOR DATA STORAGE
# =========================================================

road_buffers = {
    road: deque(maxlen=SEQUENCE_LENGTH)
    for road in ROAD_NAMES
}

latest_actual_counts = {
    road: 0
    for road in ROAD_NAMES
}

message_counts = {
    road: 0
    for road in ROAD_NAMES
}

processed_counts = {
    road: 0
    for road in ROAD_NAMES
}


# =========================================================
# 8. PREDICTED TRAFFIC DENSITY
# =========================================================

def calculate_predicted_density(vehicle_count):

    if vehicle_count <= 5:
        return "LOW"

    elif vehicle_count <= 15:
        return "MEDIUM"

    else:
        return "HIGH"


# =========================================================
# 9. LIVE LSTM PREDICTION
# =========================================================

def predict_traffic():

    prediction_rows = []

    print("\n----------------------------------------------")
    print("GENERATING LIVE LSTM PREDICTIONS")
    print("----------------------------------------------")

    for road in ROAD_NAMES:

        # Get the latest 10 MQTT readings.

        sequence = np.array(
            list(road_buffers[road]),
            dtype=float
        )

        if sequence.shape != (SEQUENCE_LENGTH, 4):

            raise ValueError(
                f"Invalid sequence shape for {road}: "
                f"{sequence.shape}"
            )

        # Apply the scaler used during model training.

        scaled_sequence = feature_scalers[
            road
        ].transform(sequence)

        # Reshape for LSTM input.

        model_input = scaled_sequence.reshape(
            1,
            SEQUENCE_LENGTH,
            len(FEATURES)
        )

        # Predict the next vehicle count.

        scaled_prediction = models[
            road
        ].predict(
            model_input,
            verbose=0
        )

        # Convert prediction back to original scale.

        prediction = target_scalers[
            road
        ].inverse_transform(
            scaled_prediction.reshape(-1, 1)
        )[0][0]

        predicted_count = max(
            0,
            int(round(float(prediction)))
        )

        predicted_density = calculate_predicted_density(
            predicted_count
        )

        actual_count = latest_actual_counts[road]

        historical_mae = mae_values.get(
            road,
            0.0
        )

        prediction_rows.append({

            "Road": road,

            "Actual_Last_Count": actual_count,

            "Predicted_Next_Count": predicted_count,

            "Predicted_Density": predicted_density,

            "MAE": historical_mae

        })

        print(
            f"{road}: Actual = {actual_count}, "
            f"Predicted = {predicted_count}, "
            f"Density = {predicted_density}"
        )

    return pd.DataFrame(prediction_rows)


# =========================================================
# 10. SAVE LIVE PREDICTIONS
# =========================================================

def save_predictions(prediction_df):

    temporary_file = PREDICTION_FILE.with_name(
        "predicted_traffic_results.tmp"
    )

    prediction_df.to_csv(
        temporary_file,
        index=False
    )

    temporary_file.replace(PREDICTION_FILE)

    print("\nLive prediction CSV updated.")


# =========================================================
# 11. DYNAMIC SIGNAL OPTIMIZATION
# =========================================================

def optimize_live_signals(prediction_df):

    print("\nCalculating dynamic signal timings...")

    optimizer_input = prediction_df[
        [
            "Road",
            "Predicted_Next_Count",
            "Predicted_Density"
        ]
    ].copy()

    signal_results = optimize_signals(
        optimizer_input
    )

    signal_df = pd.DataFrame(signal_results)

    print("\nLIVE DYNAMIC SIGNAL TIMINGS")
    print("----------------------------------------------")

    print(
        signal_df.to_string(index=False)
    )

    # Save CSV.

    temporary_csv = SIGNAL_CSV.with_name(
        "dynamic_signal_timings.tmp"
    )

    signal_df.to_csv(
        temporary_csv,
        index=False
    )

    temporary_csv.replace(SIGNAL_CSV)

    # Save JSON.

    temporary_json = SIGNAL_JSON.with_name(
        "dynamic_signal_timings.tmp.json"
    )

    with open(
        temporary_json,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            signal_results,
            file,
            indent=4
        )

    temporary_json.replace(SIGNAL_JSON)

    return signal_results


# =========================================================
# 12. PUBLISH SIGNAL TIMINGS THROUGH MQTT
# =========================================================

def publish_signal_timings(client, signal_results):

    print("\nPublishing live signal timings...")

    for result in signal_results:

        payload = json.dumps(result)

        info = client.publish(
            SIGNAL_TOPIC,
            payload,
            qos=1
        )

        if info.rc == mqtt.MQTT_ERR_SUCCESS:

            print(
                f"{result['Road']}: Signal timing published."
            )

        else:

            print(
                f"{result['Road']}: MQTT publish failed."
            )

    print("\nAll four road timings published.")


# =========================================================
# 13. CHECK WHETHER ALL ROADS HAVE NEW READINGS
# =========================================================

def all_roads_ready():

    # Every road must have 10 readings.

    for road in ROAD_NAMES:

        if len(road_buffers[road]) < SEQUENCE_LENGTH:
            return False

    # Every road must have received a new reading
    # since the previous prediction batch.

    for road in ROAD_NAMES:

        if message_counts[road] <= processed_counts[road]:
            return False

    return True


# =========================================================
# 14. PROCESS A COMPLETE LIVE PREDICTION CYCLE
# =========================================================

def process_live_cycle(client):

    global processed_counts

    prediction_df = predict_traffic()

    save_predictions(prediction_df)

    signal_results = optimize_live_signals(
        prediction_df
    )

    publish_signal_timings(
        client,
        signal_results
    )

    # Mark these sensor readings as processed.

    processed_counts = message_counts.copy()

    print("\n==============================================")
    print("LIVE PREDICTION AND SIGNAL UPDATE COMPLETED")
    print("==============================================")


# =========================================================
# 15. MQTT CALLBACKS
# =========================================================

def on_connect(client, userdata, flags, reason_code, properties):

    if reason_code == 0:

        print("\nConnected to MQTT Broker!")

        client.subscribe(
            SENSOR_TOPIC,
            qos=1
        )

        print("Subscribed to:", SENSOR_TOPIC)

        print("\nWaiting for virtual sensor readings...")

    else:

        print(
            "MQTT connection failed:",
            reason_code
        )


def on_message(client, userdata, msg):

    try:

        data = json.loads(
            msg.payload.decode("utf-8")
        )

        road = data.get("road")

        if road not in ROAD_NAMES:

            print("Unknown road received:", road)

            return

        # Extract vehicle classification counts.

        feature_values = []

        for feature in FEATURES:

            value = max(
                0,
                float(data.get(feature, 0))
            )

            feature_values.append(value)

        # Store the reading in the road's rolling sequence.

        road_buffers[road].append(
            feature_values
        )

        latest_actual_counts[road] = max(
            0,
            int(data.get("vehicle_count", sum(feature_values)))
        )

        message_counts[road] += 1

        print(
            f"{road}: Sensor reading received "
            f"({len(road_buffers[road])}/{SEQUENCE_LENGTH})"
        )

        # Wait until all four roads have sufficient
        # readings and each road has a new reading.

        if all_roads_ready():

            process_live_cycle(client)

    except Exception as error:

        print("\nLIVE MQTT PROCESSING ERROR:", error)


# =========================================================
# 16. START MQTT CONTROLLER
# =========================================================

def main():

    print("\nWaiting for MQTT sensor messages...")

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=CLIENT_ID
    )

    client.on_connect = on_connect

    client.on_message = on_message

    try:

        client.connect(
            BROKER,
            PORT,
            keepalive=60
        )

        client.loop_forever()

    except KeyboardInterrupt:

        print("\nLive controller stopped by user.")

    except Exception as error:

        print("\nMQTT CONTROLLER ERROR:", error)

    finally:

        client.disconnect()


# =========================================================
# 17. RUN
# =========================================================

if __name__ == "__main__":

    main()
