from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import cv2
import time
import json
import paho.mqtt.client as mqtt


# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = "videos/traffic.mp4"

MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TOPIC = "traffic/signal"

# YOLO confidence
CONFIDENCE_THRESHOLD = 0.20

# Send MQTT data every 2 seconds
MQTT_INTERVAL = 2


# ============================================================
# LOAD YOLO MODEL
# ============================================================

print("Loading YOLO model...")

model = YOLO("yolov8n.pt")

print("YOLO model loaded.")


# ============================================================
# INITIALIZE DEEPSORT
# ============================================================

tracker = DeepSort(
    max_age=30,
    n_init=3,
    max_iou_distance=0.7
)

print("DeepSORT tracker initialized.")


# ============================================================
# MQTT SETUP
# ============================================================

print("Connecting to MQTT broker...")

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

try:
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_start()

    print("Connected to MQTT broker!")

except Exception as e:
    print("MQTT connection failed:", e)
    exit()


# ============================================================
# OPEN VIDEO
# ============================================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Could not open video.")

    client.loop_stop()
    client.disconnect()

    exit()


print("Video opened successfully.")
print("Starting YOLO + DeepSORT tracking...")


# ============================================================
# VEHICLE CLASSES
# ============================================================

# COCO classes
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck

VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}


# ============================================================
# VARIABLES
# ============================================================

last_mqtt_time = 0


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Video finished.")
        break


    # ========================================================
    # YOLO DETECTION
    # ========================================================

    results = model(
        frame,
        verbose=False
    )

    detections = []


    # ========================================================
    # CONVERT YOLO DETECTIONS FOR DEEPSORT
    # ========================================================

    for result in results:

        boxes = result.boxes

        for box in boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            # Only vehicles
            if class_id not in VEHICLE_CLASSES:
                continue

            # Confidence filtering
            if confidence < CONFIDENCE_THRESHOLD:
                continue

            # Bounding box
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            width = x2 - x1
            height = y2 - y1

            # DeepSORT format:
            # [left, top, width, height]

            bbox = [
                x1,
                y1,
                width,
                height
            ]

            class_name = VEHICLE_CLASSES[class_id]

            detections.append(
                (
                    bbox,
                    confidence,
                    class_name
                )
            )


    # ========================================================
    # DEEPSORT TRACKING
    # ========================================================

    tracks = tracker.update_tracks(
        detections,
        frame=frame
    )


    # ========================================================
    # COUNT ACTIVE VEHICLES
    # ========================================================

    vehicle_count = 0

    vehicle_types = {
        "car": 0,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0
    }


    # ========================================================
    # DRAW TRACKING INFORMATION
    # ========================================================

    for track in tracks:

        if not track.is_confirmed():
            continue

        if track.time_since_update > 1:
            continue


        # Unique DeepSORT ID
        track_id = track.track_id

        # Bounding box
        ltrb = track.to_ltrb()

        x1, y1, x2, y2 = map(
            int,
            ltrb
        )


        # Vehicle class
        vehicle_type = track.det_class

        if vehicle_type not in vehicle_types:
            vehicle_type = "vehicle"


        # Count
        vehicle_count += 1

        if vehicle_type in vehicle_types:
            vehicle_types[vehicle_type] += 1


        # ====================================================
        # DRAW BOX
        # ====================================================

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )


        # ====================================================
        # DRAW ID + TYPE
        # ====================================================

        label = f"ID {track_id} | {vehicle_type}"

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )


    # ========================================================
    # TRAFFIC DENSITY
    # ========================================================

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


    # ========================================================
    # MQTT
    # ========================================================

    current_time = time.time()

    if current_time - last_mqtt_time >= MQTT_INTERVAL:

        traffic_data = {

            "vehicle_count": vehicle_count,

            "cars": vehicle_types["car"],

            "motorcycles": vehicle_types["motorcycle"],

            "buses": vehicle_types["bus"],

            "trucks": vehicle_types["truck"],

            "density": density,

            "green_time": green_time,

            "yellow_time": yellow_time,

            "red_time": red_time
        }


        message = json.dumps(
            traffic_data
        )


        client.publish(
            MQTT_TOPIC,
            message
        )


        print()
        print("--------------------------------------")
        print("Vehicle Count :", vehicle_count)
        print("Cars          :", vehicle_types["car"])
        print("Motorcycles   :", vehicle_types["motorcycle"])
        print("Buses         :", vehicle_types["bus"])
        print("Trucks        :", vehicle_types["truck"])
        print("Density       :", density)
        print("Green Time    :", green_time)
        print("Yellow Time   :", yellow_time)
        print("Red Time      :", red_time)
        print("MQTT Message  :", message)
        print("--------------------------------------")


        last_mqtt_time = current_time


    # ========================================================
    # DISPLAY INFORMATION
    # ========================================================

    cv2.putText(
        frame,
        f"Vehicles: {vehicle_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )


    cv2.putText(
        frame,
        f"Density: {density}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Cars: {vehicle_types['car']}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Motorcycles: {vehicle_types['motorcycle']}",
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Buses: {vehicle_types['bus']}",
        (20, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Trucks: {vehicle_types['truck']}",
        (20, 210),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    # ========================================================
    # SHOW VIDEO
    # ========================================================

    cv2.imshow(
        "Smart Traffic - YOLO + DeepSORT",
        frame
    )


    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

client.loop_stop()

client.disconnect()

print("Program stopped successfully.")