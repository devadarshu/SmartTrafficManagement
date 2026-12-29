import paho.mqtt.client as mqtt
import time

BROKER = "localhost"
PORT = 1883
TOPIC = "traffic/signal"

client = mqtt.Client()

print("Connecting to MQTT broker...")

client.connect(BROKER, PORT, 60)

print("Connected successfully!")

message = {
    "density": "HIGH",
    "green_time": 50,
    "yellow_time": 5,
    "red_time": 55
}

import json

payload = json.dumps(message)

client.publish(
    TOPIC,
    payload
)

print("Message sent:")
print(payload)

client.disconnect()

print("MQTT test completed.")