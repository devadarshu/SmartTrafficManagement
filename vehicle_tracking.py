import cv2
import csv
import os
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ============================================================
# 1. LOAD YOLOv8 MODEL
# ============================================================

model = YOLO("yolov8n.pt")

# ============================================================
# 2. CREATE DEEPSORT TRACKER
# ============================================================

tracker = DeepSort(
    max_age=30,
    n_init=3
)

# ============================================================
# 3. OPEN TRAFFIC VIDEO
# ============================================================

video_path = "videos/traffic.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

print("Video opened successfully.")
print("Starting vehicle counting and traffic-density analysis...")

# ============================================================
# 4. VEHICLE CLASSES
# ============================================================

vehicle_classes = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# ============================================================
# 5. CREATE OUTPUT FOLDER
# ============================================================

os.makedirs("output", exist_ok=True)

csv_path = "output/vehicle_counts.csv"

csv_file = open(
    csv_path,
    "w",
    newline=""
)

csv_writer = csv.writer(csv_file)

csv_writer.writerow([
    "Frame",
    "Car",
    "Motorcycle",
    "Bus",
    "Truck",
    "Total",
    "Traffic Density"
])

# ============================================================
# 6. VARIABLES
# ============================================================

frame_number = 0

# Store IDs that have already been counted
counted_ids = set()

# Current vehicle counts
vehicle_count = {
    "Car": 0,
    "Motorcycle": 0,
    "Bus": 0,
    "Truck": 0
}

# ============================================================
# 7. PROCESS VIDEO
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    # ========================================================
    # 8. YOLO DETECTION
    # ========================================================

    results = model(
        frame,
        imgsz=1280,
        verbose=False
    )

    detections = []

    # ========================================================
    # 9. EXTRACT VEHICLES
    # ========================================================

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            if class_id in vehicle_classes and confidence > 0.20:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                width = x2 - x1
                height = y2 - y1

                class_name = vehicle_classes[class_id]

                detections.append(
                    (
                        [x1, y1, width, height],
                        confidence,
                        class_name
                    )
                )

    # ========================================================
    # 10. DEEPSORT TRACKING
    # ========================================================

    tracks = tracker.update_tracks(
        detections,
        frame=frame
    )

    # ========================================================
    # 11. PROCESS TRACKS
    # ========================================================

    for track in tracks:

        if not track.is_confirmed():
            continue

        track_id = track.track_id

        class_name = track.get_det_class()

        # ====================================================
        # COUNT UNIQUE VEHICLE
        # ====================================================

        if track_id not in counted_ids:

            counted_ids.add(track_id)

            if class_name in vehicle_count:

                vehicle_count[class_name] += 1

        # ====================================================
        # GET BOUNDING BOX
        # ====================================================

        l, t, r, b = track.to_ltrb()

        l = int(l)
        t = int(t)
        r = int(r)
        b = int(b)

        # ====================================================
        # DRAW BOX
        # ====================================================

        cv2.rectangle(
            frame,
            (l, t),
            (r, b),
            (0, 255, 0),
            2
        )

        # ====================================================
        # DISPLAY ID
        # ====================================================

        label = f"{class_name} ID: {track_id}"

        cv2.putText(
            frame,
            label,
            (l, max(t - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # ========================================================
    # 12. CALCULATE TOTAL
    # ========================================================

    total_vehicles = (
        vehicle_count["Car"]
        + vehicle_count["Motorcycle"]
        + vehicle_count["Bus"]
        + vehicle_count["Truck"]
    )

    # ========================================================
    # 13. TRAFFIC DENSITY
    # ========================================================

    if total_vehicles <= 10:

        traffic_density = "LOW"

    elif total_vehicles <= 25:

        traffic_density = "MEDIUM"

    else:

        traffic_density = "HIGH"

    # ========================================================
    # 14. DISPLAY COUNT PANEL
    # ========================================================

    cv2.rectangle(
        frame,
        (10, 10),
        (300, 190),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        f"Cars: {vehicle_count['Car']}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Motorcycles: {vehicle_count['Motorcycle']}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Buses: {vehicle_count['Bus']}",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Trucks: {vehicle_count['Truck']}",
        (20, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Total: {total_vehicles}",
        (20, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    # ========================================================
    # 15. DISPLAY TRAFFIC DENSITY
    # ========================================================

    cv2.putText(
        frame,
        f"Traffic Density: {traffic_density}",
        (330, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    # ========================================================
    # 16. SAVE DATA TO CSV
    # ========================================================

    csv_writer.writerow([
        frame_number,
        vehicle_count["Car"],
        vehicle_count["Motorcycle"],
        vehicle_count["Bus"],
        vehicle_count["Truck"],
        total_vehicles,
        traffic_density
    ])

    # ========================================================
    # 17. DISPLAY VIDEO
    # ========================================================

    cv2.imshow(
        "Smart Traffic - Vehicle Counting & Density",
        frame
    )

    # ========================================================
    # 18. PRESS Q TO EXIT
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

# ============================================================
# 19. RELEASE RESOURCES
# ============================================================

cap.release()

csv_file.close()

cv2.destroyAllWindows()

# ============================================================
# 20. FINAL RESULTS
# ============================================================

print("\n======================================")
print("TRAFFIC ANALYSIS COMPLETED")
print("======================================")

print(f"Cars: {vehicle_count['Car']}")
print(f"Motorcycles: {vehicle_count['Motorcycle']}")
print(f"Buses: {vehicle_count['Bus']}")
print(f"Trucks: {vehicle_count['Truck']}")
print(f"Total Vehicles: {total_vehicles}")
print(f"Traffic Density: {traffic_density}")

print("CSV saved to:")
print(csv_path)

print("======================================")