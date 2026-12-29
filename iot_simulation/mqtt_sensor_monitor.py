
import json
import time
from datetime import datetime

import paho.mqtt.client as mqtt

# ---------------------------------------
# MQTT CONFIGURATION
# ---------------------------------------

BROKER = "localhost"
PORT = 1883

SENSOR_TIMEOUT = 12
DISPLAY_INTERVAL = 3

# ---------------------------------------
# SENSOR MONITORING DATA
# ---------------------------------------

sensors = {
    "ROAD_1": {
        "sensor_id": "SENSOR_01",
        "status": "UNKNOWN",
        "last_seen": None,
        "reading": None
    },
    "ROAD_2": {
        "sensor_id": "SENSOR_02",
        "status": "UNKNOWN",
        "last_seen": None,
        "reading": None
    },
    "ROAD_3": {
        "sensor_id": "SENSOR_03",
        "status": "UNKNOWN",
        "last_seen": None,
        "reading": None
    },
    "ROAD_4": {
        "sensor_id": "SENSOR_04",
        "status": "UNKNOWN",
        "last_seen": None,
        "reading": None
    }
}

# ---------------------------------------
# MQTT CONNECTION
# ---------------------------------------

def on_connect(client, userdata, flags, reason_code, properties):

    if reason_code == 0:

        print("\nConnected to MQTT broker successfully.")

        client.subscribe("traffic/+/sensor", qos=1)
        client.subscribe("traffic/+/status", qos=1)

        print("Subscribed to all road sensor topics.")

    else:
        print("MQTT connection failed:", reason_code)


# ---------------------------------------
# RECEIVE SENSOR MESSAGES
# ---------------------------------------

def on_message(client, userdata, message):

    try:

        data = json.loads(message.payload.decode("utf-8"))

        topic = message.topic
        parts = topic.split("/")

        if len(parts) != 3:
            return

        road_number = parts[1].replace("road", "ROAD_")

        if road_number not in sensors:
            return

        sensor = sensors[road_number]

        if parts[2] == "sensor":

            sensor["reading"] = data
            sensor["last_seen"] = time.time()
            sensor["status"] = "ONLINE"

        elif parts[2] == "status":

            reported_status = data.get("status", "UNKNOWN")

            sensor["status"] = reported_status

            if reported_status == "ONLINE":
                # Status messages alone do not prove recent data flow.
                pass

    except (json.JSONDecodeError, UnicodeDecodeError):
        print("Received invalid MQTT message:", message.topic)


# ---------------------------------------
# CHECK SENSOR COMMUNICATION
# ---------------------------------------

def check_sensor_status():

    current_time = time.time()

    for road, sensor in sensors.items():

        last_seen = sensor["last_seen"]

        if sensor["status"] == "OFFLINE":
            continue

        if last_seen is None:
            if sensor["status"] != "OFFLINE":
                sensor["status"] = "UNKNOWN"

        elif current_time - last_seen > SENSOR_TIMEOUT:
            sensor["status"] = "STALE"

        else:
            sensor["status"] = "ONLINE"


# ---------------------------------------
# DISPLAY MONITORING DASHBOARD
# ---------------------------------------

def display_dashboard():

    check_sensor_status()

    print("\n")
    print("=" * 65)
    print("       SMART TRAFFIC IoT SENSOR MONITORING SYSTEM")
    print("=" * 65)

    print(
        f"{'ROAD':<12}"
        f"{'SENSOR ID':<15}"
        f"{'VEHICLES':<12}"
        f"{'DENSITY':<12}"
        f"{'STATUS':<12}"
    )

    print("-" * 65)

    for road, sensor in sensors.items():

        reading = sensor["reading"]

        if reading:

            vehicles = reading.get("vehicle_count", 0)
            density = reading.get("traffic_density", "UNKNOWN")

        else:

            vehicles = "-"
            density = "-"

        print(
            f"{road:<12}"
            f"{sensor['sensor_id']:<15}"
            f"{str(vehicles):<12}"
            f"{density:<12}"
            f"{sensor['status']:<12}"
        )

    online = sum(
        1 for sensor in sensors.values()
        if sensor["status"] == "ONLINE"
    )

    offline = sum(
        1 for sensor in sensors.values()
        if sensor["status"] == "OFFLINE"
    )

    stale = sum(
        1 for sensor in sensors.values()
        if sensor["status"] == "STALE"
    )

    unknown = sum(
        1 for sensor in sensors.values()
        if sensor["status"] == "UNKNOWN"
    )

    print("-" * 65)

    print("ONLINE SENSORS :", online)
    print("OFFLINE SENSORS:", offline)
    print("STALE SENSORS  :", stale)
    print("UNKNOWN SENSORS:", unknown)

    print(
        "LAST UPDATED:",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    print("=" * 65)


# ---------------------------------------
# MAIN PROGRAM
# ---------------------------------------

def main():

    print("\nStarting MQTT sensor monitoring...")

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id="SMART_TRAFFIC_MONITOR"
    )

    client.on_connect = on_connect
    client.on_message = on_message

    try:

        client.connect(BROKER, PORT, keepalive=30)

        client.loop_start()

        while True:

            time.sleep(DISPLAY_INTERVAL)

            display_dashboard()

    except KeyboardInterrupt:

        print("\nStopping sensor monitoring...")

    except Exception as error:

        print("\nMQTT monitoring error:", error)

    finally:

        client.loop_stop()
        client.disconnect()

        print("Monitoring stopped.")


if __name__ == "__main__":
    main()
