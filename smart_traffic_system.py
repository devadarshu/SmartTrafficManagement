import cv2
import csv
import os
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort


# ============================================================
# 1. LOAD YOLO MODEL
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
# 3. OPEN VIDEO
# ============================================================

video_path = "videos/traffic.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():

    print("Error: Could not open video.")
    exit()

print("==============================================")
print(" SMART TRAFFIC MANAGEMENT SYSTEM")
print("==============================================")
print("Video opened successfully.")
print("Starting AI traffic analysis...")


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
# 5. OUTPUT DIRECTORY
# ============================================================

os.makedirs("output", exist_ok=True)


# ============================================================
# 6. CSV FILE
# ============================================================

csv_path = "output/traffic_analysis.csv"

csv_file = open(
    csv_path,
    "w",
    newline=""
)

csv_writer = csv.writer(csv_file)

csv_writer.writerow([
    "Frame",
    "Cars",
    "Motorcycles",
    "Buses",
    "Trucks",
    "Total Vehicles",
    "Traffic Density",
    "Green Time",
    "Yellow Time",
    "Red Time"
])


# ============================================================
# 7. VARIABLES
# ============================================================

frame_number = 0

counted_ids = set()

vehicle_count = {
    "Car": 0,
    "Motorcycle": 0,
    "Bus": 0,
    "Truck": 0
}


# ============================================================
# 8. SIGNAL TIMING FUNCTION
# ============================================================

def calculate_signal_timing(total_vehicles):

    if total_vehicles <= 10:

        density = "LOW"

        green_time = 20
        yellow_time = 5
        red_time = 25

    elif total_vehicles <= 25:

        density = "MEDIUM"

        green_time = 35
        yellow_time = 5
        red_time = 40

    else:

        density = "HIGH"

        green_time = 50
        yellow_time = 5
        red_time = 55

    return density, green_time, yellow_time, red_time


# ============================================================
# 9. PROCESS VIDEO
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1


    # ========================================================
    # YOLO DETECTION
    # ========================================================

    results = model(
        frame,
        imgsz=1280,
        verbose=False
    )


    detections = []


    # ========================================================
    # EXTRACT VEHICLES
    # ========================================================

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])

            confidence = float(box.conf[0])


            if class_id in vehicle_classes and confidence > 0.25:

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
    # DEEPSORT TRACKING
    # ========================================================

    tracks = tracker.update_tracks(
        detections,
        frame=frame
    )


    # ========================================================
    # PROCESS TRACKS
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
        # BOUNDING BOX
        # ====================================================

        l, t, r, b = track.to_ltrb()

        l = int(l)
        t = int(t)
        r = int(r)
        b = int(b)


        cv2.rectangle(
            frame,
            (l, t),
            (r, b),
            (0, 255, 0),
            2
        )


        # ====================================================
        # VEHICLE LABEL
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
    # TOTAL VEHICLES
    # ========================================================

    total_vehicles = (
        vehicle_count["Car"]
        + vehicle_count["Motorcycle"]
        + vehicle_count["Bus"]
        + vehicle_count["Truck"]
    )


    # ========================================================
    # TRAFFIC DENSITY
    # ========================================================

    density, green_time, yellow_time, red_time = calculate_signal_timing(
        total_vehicles
    )


    # ========================================================
    # DRAW INFORMATION PANEL
    # ========================================================

    cv2.rectangle(
        frame,
        (10, 10),
        (330, 220),
        (0, 0, 0),
        -1
    )


    cv2.putText(
        frame,
        f"Cars: {vehicle_count['Car']}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Motorcycles: {vehicle_count['Motorcycle']}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Buses: {vehicle_count['Bus']}",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Trucks: {vehicle_count['Truck']}",
        (20, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Total Vehicles: {total_vehicles}",
        (20, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Density: {density}",
        (20, 215),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )


    # ========================================================
    # SIGNAL INFORMATION
    # ========================================================

    cv2.rectangle(
        frame,
        (350, 10),
        (650, 150),
        (0, 0, 0),
        -1
    )


    cv2.putText(
        frame,
        "SIGNAL OPTIMIZATION",
        (370, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"GREEN : {green_time} sec",
        (370, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2
    )


    cv2.putText(
        frame,
        f"YELLOW: {yellow_time} sec",
        (370, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"RED   : {red_time} sec",
        (370, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2
    )


    # ========================================================
    # SAVE DATA
    # ========================================================

    csv_writer.writerow([
        frame_number,
        vehicle_count["Car"],
        vehicle_count["Motorcycle"],
        vehicle_count["Bus"],
        vehicle_count["Truck"],
        total_vehicles,
        density,
        green_time,
        yellow_time,
        red_time
    ])


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(
        "Smart Traffic Management System",
        frame
    )


    # ========================================================
    # PRESS Q TO EXIT
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ============================================================
# 10. RELEASE
# ============================================================

cap.release()

csv_file.close()

cv2.destroyAllWindows()


# ============================================================
# 11. FINAL RESULTS
# ============================================================

print("\n==============================================")
print(" TRAFFIC ANALYSIS COMPLETED")
print("==============================================")

print(f"Cars         : {vehicle_count['Car']}")
print(f"Motorcycles  : {vehicle_count['Motorcycle']}")
print(f"Buses        : {vehicle_count['Bus']}")
print(f"Trucks       : {vehicle_count['Truck']}")
print(f"Total        : {total_vehicles}")
print(f"Density      : {density}")

print("\nSIGNAL TIMING")
print(f"Green        : {green_time} seconds")
print(f"Yellow       : {yellow_time} seconds")
print(f"Red          : {red_time} seconds")

print("\nData saved to:")
print(csv_path)

print("==============================================")