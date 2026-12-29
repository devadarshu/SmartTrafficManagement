
import json
import time
from pathlib import Path

import pandas as pd
import paho.mqtt.client as mqtt


# -----------------------------------------
# 1. CONFIGURATION
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "output"
    / "signal_optimization"
    / "dynamic_signal_timings.csv"
)

BROKER = "localhost"
PORT = 1883
TOPIC = "traffic/signal"

CLIENT_ID = "smart_traffic_publisher"


# -----------------------------------------
# 2. LOAD SIGNAL TIMINGS
# -----------------------------------------

def load_signal_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Signal timing file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    required_columns = [
        "Road",
        "Predicted_Vehicles",
        "Predicted_Density",
        "Green_Time_Seconds",
        "Yellow_Time_Seconds",
        "Red_Time_Seconds",
        "Total_Cycle_Seconds"
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Missing column: {column}"
            )

    return data


# -----------------------------------------
# 3. MQTT CONNECTION
# -----------------------------------------

def on_connect(client, userdata, flags, reason_code, properties):

    if reason_code == 0:
        print("\nConnected to Mosquitto MQTT broker!")
    else:
        print("\nMQTT connection failed:", reason_code)


# -----------------------------------------
# 4. PUBLISH SIGNAL INFORMATION
# -----------------------------------------

def main():

    print("\n====================================")
    print(" SMART TRAFFIC MQTT PUBLISHER")
    print("====================================")

    data = load_signal_data()

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=CLIENT_ID
    )

    client.on_connect = on_connect

    try:

        print("\nConnecting to MQTT broker...")

        client.connect(
            BROKER,
            PORT,
            keepalive=60
        )

        client.loop_start()

        # Wait until the connection is established.
        deadline = time.time() + 10

        while not client.is_connected():

            if time.time() > deadline:
                raise TimeoutError(
                    "MQTT connection timed out."
                )

            time.sleep(0.1)

        for _, row in data.iterrows():

            message = {
                "Road": str(row["Road"]),
                "Predicted_Vehicles": int(
                    row["Predicted_Vehicles"]
                ),
                "Predicted_Density": str(
                    row["Predicted_Density"]
                ),
                "Green_Time_Seconds": int(
                    row["Green_Time_Seconds"]
                ),
                "Yellow_Time_Seconds": int(
                    row["Yellow_Time_Seconds"]
                ),
                "Red_Time_Seconds": int(
                    row["Red_Time_Seconds"]
                ),
                "Total_Cycle_Seconds": int(
                    row["Total_Cycle_Seconds"]
                )
            }

            payload = json.dumps(message)

            info = client.publish(
                TOPIC,
                payload,
                qos=1
            )

            info.wait_for_publish(timeout=10)

            if not info.is_published():
                raise RuntimeError(
                    f"Message not published for {row['Road']}"
                )

            print("\nPublished successfully:")
            print(payload)

            time.sleep(1)

        print("\nAll four road messages published!")

    except Exception as error:

        print("\nMQTT ERROR:", error)

    finally:

        if client.is_connected():
            client.disconnect()

        client.loop_stop()


if __name__ == "__main__":
    main()
