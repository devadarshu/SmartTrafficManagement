from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import cv2
import paho.mqtt.client as mqtt
import json
import time

# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = "videos/traffic.mp4"

# MQTT settings
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TOPIC = "traffic/signal"

# YOLO settings
MODEL_PATH = "yolov8n.pt"
CONFIDENCE = 0.20
IMAGE_SIZE = 960

# Publish MQTT data every 1 second
PUBLISH_INTERVAL = 1.0


# ============================================================
# LOAD YOLO
# ============================================================

print("Loading YOLO model...")
model = YOLO(MODEL_PATH)

print("YOLO model loaded successfully!")


# ============================================================
# INITIALIZE DEEPSORT
# ============================================================

tracker = DeepSort(
    max_age=30,
    n_init=2,
    nms_max_overlap=1.0,
    max_cosine_distance=0.3
)

print("DeepSORT initialized successfully!")


# ============================================================
# MQTT SETUP
# ============================================================

print("Connecting to MQTT broker...")

mqtt_client = mqtt.Client()

try:
    mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
    mqtt_client.loop_start()
    print("Connected to MQTT broker successfully!")

except Exception as e:
    print("MQTT connection failed!")
    print("Error:", e)
    print("Make sure Mosquitto is running.")
    mqtt_client = None


# ============================================================
# VEHICLE CLASSES
# ============================================================

# COCO class IDs used by YOLO
#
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
# DENSITY FUNCTION
# ============================================================

def calculate_density(vehicle_count):

    if vehicle_count <= 5:
        return "LOW"

    elif vehicle_count <= 12:
        return "MEDIUM"

    else:
        return "HIGH"


# ============================================================
# SIGNAL TIMING FUNCTION
# ============================================================

def calculate_signal_time(density):

    if density == "LOW":

        green_time = 20
        yellow_time = 5
        red_time = 25

    elif density == "MEDIUM":

        green_time = 35
        yellow_time = 5
        red_time = 40

    else:

        green_time = 50
        yellow_time = 5
        red_time = 55

    return green_time, yellow_time, red_time


# ============================================================
# OPEN VIDEO
# ============================================================

print("Opening traffic video...")

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():

    print("ERROR: Could not open video.")
    print("Check that this file exists:")
    print(VIDEO_PATH)

    if mqtt_client:
        mqtt_client.loop_stop()
        mqtt_client.disconnect()

    exit()


print("Traffic video opened successfully!")


# ============================================================
# VIDEO INFORMATION
# ============================================================

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print()
print("Video information:")
print("Width :", frame_width)
print("Height:", frame_height)
print("FPS   :", fps)
print()


# ============================================================
# VARIABLES
# ============================================================

last_publish_time = 0

current_density = "LOW"
current_vehicle_count = 0

last_green = 20
last_yellow = 5
last_red = 25

frame_number = 0


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Video finished.")
        break

    frame_number += 1

    # --------------------------------------------------------
    # YOLO DETECTION
    # --------------------------------------------------------

    results = model.predict(
        frame,
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        verbose=False
    )

    result = results[0]

    detections = []

    # --------------------------------------------------------
    # EXTRACT VEHICLE DETECTIONS
    # --------------------------------------------------------

    if result.boxes is not None:

        boxes = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)

        for box, confidence, class_id in zip(
            boxes,
            confidences,
            class_ids
        ):

            # Only track vehicles
            if class_id not in VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = box

            width = x2 - x1
            height = y2 - y1

            # DeepSORT format:
            # [left, top, width, height]

            detections.append(
                (
                    [float(x1), float(y1), float(width), float(height)],
                    float(confidence),
                    VEHICLE_CLASSES[class_id]
                )
            )

    # --------------------------------------------------------
    # DEEPSORT TRACKING
    # --------------------------------------------------------

    tracks = tracker.update_tracks(
        detections,
        frame=frame
    )

    active_tracks = []

    for track in tracks:

        if not track.is_confirmed():
            continue

        if track.time_since_update > 1:
            continue

        track_id = track.track_id

        active_tracks.append(track_id)

        # Get bounding box
        ltrb = track.to_ltrb()

        x1, y1, x2, y2 = map(int, ltrb)

        # Get vehicle class
        vehicle_type = track.get_det_class()

        if vehicle_type is None:
            vehicle_type = "vehicle"

        # ----------------------------------------------------
        # DRAW TRACKING BOX
        # ----------------------------------------------------

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Vehicle label
        label = f"{vehicle_type} ID:{track_id}"

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # Track center
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        cv2.circle(
            frame,
            (center_x, center_y),
            4,
            (0, 0, 255),
            -1
        )

    # --------------------------------------------------------
    # VEHICLE COUNT
    # --------------------------------------------------------

    current_vehicle_count = len(active_tracks)

    # --------------------------------------------------------
    # CALCULATE TRAFFIC DENSITY
    # --------------------------------------------------------

    current_density = calculate_density(
        current_vehicle_count
    )

    # --------------------------------------------------------
    # CALCULATE SIGNAL TIMING
    # --------------------------------------------------------

    green_time, yellow_time, red_time = calculate_signal_time(
        current_density
    )

    last_green = green_time
    last_yellow = yellow_time
    last_red = red_time

    # --------------------------------------------------------
    # MQTT PUBLISH
    # --------------------------------------------------------

    current_time = time.time()

    if current_time - last_publish_time >= PUBLISH_INTERVAL:

        mqtt_data = {
            "density": current_density,
            "vehicle_count": current_vehicle_count,
            "green_time": green_time,
            "yellow_time": yellow_time,
            "red_time": red_time
        }

        if mqtt_client is not None:

            try:

                payload = json.dumps(mqtt_data)

                mqtt_client.publish(
                    MQTT_TOPIC,
                    payload
                )

                print(
                    f"MQTT Sent: {payload}"
                )

            except Exception as e:

                print(
                    "MQTT publish error:",
                    e
                )

        last_publish_time = current_time

    # ========================================================
    # DISPLAY INFORMATION
    # ========================================================

    # Background information panel
    cv2.rectangle(
        frame,
        (10, 10),
        (390, 145),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        f"Vehicles: {current_vehicle_count}",
        (25, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Density: {current_density}",
        (25, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Green: {green_time}s",
        (25, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Yellow: {yellow_time}s  Red: {red_time}s",
        (25, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # SHOW FRAME
    # --------------------------------------------------------

    cv2.imshow(
        "Smart Traffic - YOLO + DeepSORT",
        frame
    )

    # ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

if mqtt_client is not None:

    mqtt_client.loop_stop()
    mqtt_client.disconnect()

print()
print("Smart Traffic Management System stopped.")