
import json
import paho.mqtt.client as mqtt


BROKER = "localhost"
PORT = 1883
TOPIC = "traffic/signal"


def on_connect(client, userdata, flags, reason_code, properties):

    if reason_code == 0:

        print("\nConnected to MQTT broker!")
        print("Subscribed to:", TOPIC)

        client.subscribe(TOPIC, qos=1)

    else:

        print("Connection failed:", reason_code)


def on_message(client, userdata, message):

    try:

        data = json.loads(
            message.payload.decode("utf-8")
        )

        print("\n================================")
        print(" RECEIVED TRAFFIC SIGNAL DATA")
        print("================================")

        print("Road:", data["Road"])
        print("Predicted Vehicles:", data["Predicted_Vehicles"])
        print("Density:", data["Predicted_Density"])

        print(
            "Green Time:",
            data["Green_Time_Seconds"],
            "seconds"
        )

        print(
            "Yellow Time:",
            data["Yellow_Time_Seconds"],
            "seconds"
        )

        print(
            "Red Time:",
            data["Red_Time_Seconds"],
            "seconds"
        )

        print(
            "Total Cycle:",
            data["Total_Cycle_Seconds"],
            "seconds"
        )

    except (ValueError, KeyError) as error:

        print("Invalid MQTT message:", error)


def main():

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id="smart_traffic_subscriber"
    )

    client.on_connect = on_connect
    client.on_message = on_message

    print("Starting MQTT subscriber...")
    print("Waiting for traffic signal messages...")
    print("Press CTRL + C to stop.")

    try:

        client.connect(
            BROKER,
            PORT,
            keepalive=60
        )

        client.loop_forever()

    except KeyboardInterrupt:

        print("\nSubscriber stopped.")

    except Exception as error:

        print("\nMQTT ERROR:", error)

    finally:

        client.disconnect()


if __name__ == "__main__":
    main()
