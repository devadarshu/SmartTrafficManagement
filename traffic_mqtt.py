from ultralytics import YOLO
import cv2
import paho.mqtt.client as mqtt
import json
import time

# ==============================
# CONFIGURATION
# ==============================

VIDEO_PATH = "videos/traffic.mp4"

MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TOPIC = "traffic/signal"

# Send MQTT message every 2 seconds
MQTT_INTERVAL = 2

# ==============================
# LOAD YOLO MODEL
# ==============================

print("Loading YOLO model...")
model = YOLO("yolov8n.pt")

# COCO vehicle classes
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck
VEHICLE_CLASSES = [2, 3, 5, 7]

# ==============================
# MQTT SETUP
# ==============================

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

try:
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_start()
    print("Connected to MQTT broker!")
except Exception as e:
    print("MQTT connection failed:", e)
    exit()

# ==============================
# OPEN VIDEO
# ==============================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Could not open video.")
    client.loop_stop()
    client.disconnect()
    exit()

print("Video opened successfully.")
print("Starting traffic detection...")

last_mqtt_time = 0

# ==============================
# MAIN LOOP
# ==============================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Video finished.")
        break

    # Run YOLO
    results = model(frame, verbose=False)

    vehicle_count = 0

    # ==============================
    # COUNT VEHICLES
    # ==============================

    for result in results:

        boxes = result.boxes

        for box in boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            if class_id in VEHICLE_CLASSES and confidence > 0.4:
                vehicle_count += 1

    # ==============================
    # DETERMINE TRAFFIC DENSITY
    # ==============================

    if vehicle_count <= 5:
        density = "LOW"

        green_time = 20
        yellow_time = 5
        red_time = 25

    elif vehicle_count <= 10:
        density = "MEDIUM"

        green_time = 35
        yellow_time = 5
        red_time = 40

    else:
        density = "HIGH"

        green_time = 50
        yellow_time = 5
        red_time = 55

    # ==============================
    # SEND MQTT DATA
    # ==============================

    current_time = time.time()

    if current_time - last_mqtt_time >= MQTT_INTERVAL:

        data = {
            "vehicle_count": vehicle_count,
            "density": density,
            "green_time": green_time,
            "yellow_time": yellow_time,
            "red_time": red_time
        }

        message = json.dumps(data)

        client.publish(MQTT_TOPIC, message)

        print("--------------------------------")
        print("Vehicle Count :", vehicle_count)
        print("Density       :", density)
        print("Green Time    :", green_time)
        print("Yellow Time   :", yellow_time)
        print("Red Time      :", red_time)
        print("MQTT Sent     :", message)

        last_mqtt_time = current_time

    # ==============================
    # DISPLAY DETECTION
    # ==============================

    annotated_frame = results[0].plot()

    cv2.putText(
        annotated_frame,
        f"Vehicles: {vehicle_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Density: {density}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.imshow("Smart Traffic Management", annotated_frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==============================
# CLEANUP
# ==============================

cap.release()
cv2.destroyAllWindows()

client.loop_stop()
client.disconnect()

print("Program stopped.")