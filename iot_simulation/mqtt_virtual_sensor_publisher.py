
import json
import time
from pathlib import Path

import paho.mqtt.client as mqtt

from virtual_road_sensors import (
    SENSORS,
    load_traffic_data,
    generate_sensor_reading
)

# -----------------------------------
# MQTT CONFIGURATION
# -----------------------------------

MQTT_BROKER = "localhost"
MQTT_PORT = 1883

PUBLISH_INTERVAL = 3

BASE_DIR = Path(__file__).resolve().parent

# -----------------------------------
# SENSOR TOPICS
# -----------------------------------

def get_sensor_topics(road):

    road_number = road.split("_")[1]
    base = f"traffic/road{road_number}"

    return (
        f"{base}/sensor",
        f"{base}/status"
    )


# -----------------------------------
# CREATE MQTT CLIENTS
# -----------------------------------

clients = {}


def create_sensor_client(road, sensor_id):

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id=f"{sensor_id}_CLIENT"
    )

    sensor_topic, status_topic = get_sensor_topics(road)

    # Automatically publish OFFLINE if connection is lost
    client.will_set(
        status_topic,
        payload=json.dumps({
            "sensor_id": sensor_id,
            "road": road,
            "status": "OFFLINE"
        }),
        qos=1,
        retain=True
    )

    def on_connect(client, userdata, flags, reason_code, properties):

        if reason_code == 0:
            print(f"{sensor_id} connected successfully.")

            client.publish(
                status_topic,
                json.dumps({
                    "sensor_id": sensor_id,
                    "road": road,
                    "status": "ONLINE"
                }),
                qos=1,
                retain=True
            )

        else:
            print(f"{sensor_id} connection failed: {reason_code}")

    client.on_connect = on_connect

    client.connect(
        MQTT_BROKER,
        MQTT_PORT,
        keepalive=30
    )

    client.loop_start()

    clients[road] = client


# -----------------------------------
# PUBLISH SENSOR DATA
# -----------------------------------

def publish_sensor_data(client, road, reading):

    sensor_topic, status_topic = get_sensor_topics(road)

    payload = json.dumps(reading)

    result = client.publish(
        sensor_topic,
        payload=payload,
        qos=1,
        retain=False
    )

    result.wait_for_publish(timeout=5)

    if result.rc == mqtt.MQTT_ERR_SUCCESS:
        print(f"\nPUBLISHED: {sensor_topic}")
        print(payload)

    else:
        print(f"Publish failed for {road}: {result.rc}")


# -----------------------------------
# MAIN PROGRAM
# -----------------------------------

def main():

    print("\nSMART TRAFFIC MANAGEMENT")
    print("MQTT VIRTUAL IoT SENSOR NETWORK")

    print("\nLoading traffic dataset...")

    road_data = load_traffic_data()

    print("Dataset loaded.")

    # Create four independent MQTT clients
    for road, sensor_id in SENSORS.items():

        create_sensor_client(road, sensor_id)

    print("\nWaiting for MQTT connections...")

    timeout = time.time() + 10

    while time.time() < timeout:

        if all(client.is_connected() for client in clients.values()):
            break

        time.sleep(0.2)

    if not all(client.is_connected() for client in clients.values()):
        print("ERROR: Not all sensors connected to MQTT.")
        return

    print("\nAll four sensors connected!")
    print("Publishing traffic data. Press CTRL+C to stop.")

    index = 0

    try:

        while True:

            for road in SENSORS:

                reading = generate_sensor_reading(
                    road,
                    road_data[road],
                    index
                )

                client = clients[road]

                publish_sensor_data(
                    client,
                    road,
                    reading
                )

            index += 1

            time.sleep(PUBLISH_INTERVAL)

    except KeyboardInterrupt:

        print("\nStopping virtual IoT sensors...")

    finally:

        for road, client in clients.items():

            sensor_topic, status_topic = get_sensor_topics(road)

            if client.is_connected():

                client.publish(
                    status_topic,
                    json.dumps({
                        "sensor_id": SENSORS[road],
                        "road": road,
                        "status": "OFFLINE"
                    }),
                    qos=1,
                    retain=True
                )

                client.disconnect()

            client.loop_stop()

        print("All virtual sensors stopped.")


if __name__ == "__main__":
    main()
