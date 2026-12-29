
import os
import glob
import cv2
import csv
import math
import numpy as np

from collections import defaultdict
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(
    BASE_DIR, "dataset", "drone_frames"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "yolov8s.pt"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "output", "trajectory"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. SETTINGS
# ==========================================

MAX_FRAMES = 200

CONFIDENCE = 0.25

IMAGE_SIZE = 1280

FPS = 10

# Minimum observations required for
# trajectory direction estimation.
MIN_POINTS = 12

# Turning angle threshold
TURN_THRESHOLD = 35


# ==========================================
# 3. LOAD YOLO MODEL
# ==========================================

print("=" * 45)
print(" SMART TRAFFIC - TRAJECTORY ANALYSIS")
print("=" * 45)

print("\nLoading YOLOv8s model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = YOLO(MODEL_PATH)

print("YOLOv8s loaded successfully!")


# ==========================================
# 4. INITIALIZE DEEPSORT
# ==========================================

print("\nInitializing DeepSORT...")

tracker = DeepSort(
    max_age=20,
    n_init=2,
    max_iou_distance=0.7,
    max_cosine_distance=0.3,
    nn_budget=100,
    embedder="mobilenet",
    half=False
)

print("DeepSORT initialized successfully!")


# ==========================================
# 5. LOAD DATASET IMAGES
# ==========================================

extensions = ["*.jpg", "*.jpeg", "*.png"]

image_files = []

for ext in extensions:
    image_files.extend(
        glob.glob(os.path.join(DATASET_DIR, ext))
    )

image_files = sorted(image_files)

if not image_files:
    raise FileNotFoundError(
        "No dataset images found!"
    )

image_files = image_files[:MAX_FRAMES]

print("\nTotal images selected:", len(image_files))


# ==========================================
# 6. TRAJECTORY STORAGE
# ==========================================

# Stores the centre positions of each vehicle.

trajectories = defaultdict(list)

vehicle_classes = {}

observation_data = []


# ==========================================
# 7. INITIALIZE OUTPUT VIDEO
# ==========================================

video_writer = None

video_path = os.path.join(
    OUTPUT_DIR,
    "trajectory_output.mp4"
)


# ==========================================
# 8. PROCESS EACH FRAME
# ==========================================

print("\nStarting trajectory analysis...\n")

for frame_index, image_path in enumerate(image_files):

    frame = cv2.imread(image_path)

    if frame is None:
        print("Skipping unreadable image:", image_path)
        continue

    # YOLO vehicle detection
    results = model.predict(
        frame,
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        iou=0.45,
        classes=[2, 3, 5, 7],
        verbose=False
    )

    detections = []

    for result in results:

        for box in result.boxes:

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

            confidence = float(box.conf[0])

            class_id = int(box.cls[0])

            class_name = model.names[class_id]

            width = x2 - x1
            height = y2 - y1

            detections.append(
                [
                    [
                        float(x1),
                        float(y1),
                        float(width),
                        float(height)
                    ],
                    confidence,
                    class_name
                ]
            )

    # DeepSORT tracking
    tracks = tracker.update_tracks(
        detections,
        frame=frame
    )

    # Process confirmed tracks
    for track in tracks:

        if not track.is_confirmed():
            continue

        if track.time_since_update > 1:
            continue

        track_id = str(track.track_id)

        class_name = track.get_det_class()

        if class_name is None:
            class_name = "Vehicle"

        # Bounding box coordinates
        x1, y1, x2, y2 = track.to_ltrb()

        # Vehicle centre position
        center_x = int((x1 + x2) / 2)

        center_y = int((y1 + y2) / 2)

        # Store trajectory
        trajectories[track_id].append(
            (center_x, center_y)
        )

        vehicle_classes[track_id] = class_name

        observation_data.append(
            [
                frame_index,
                track_id,
                class_name,
                center_x,
                center_y
            ]
        )

        # Draw bounding box
        cv2.rectangle(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 255, 0),
            2
        )

        # Display vehicle ID
        cv2.putText(
            frame,
            f"{class_name} ID:{track_id}",
            (int(x1), max(20, int(y1) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    # ======================================
    # 9. DRAW VEHICLE TRAJECTORIES
    # ======================================

    for track_id, points in trajectories.items():

        if len(points) < 2:
            continue

        for i in range(1, len(points)):

            cv2.line(
                frame,
                points[i - 1],
                points[i],
                (255, 0, 0),
                2
            )

        # Draw current centre point
        cv2.circle(
            frame,
            points[-1],
            4,
            (0, 0, 255),
            -1
        )

    # Display frame number
    cv2.putText(
        frame,
        f"Frame: {frame_index + 1}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2
    )

    # Initialize video writer
    if video_writer is None:

        height, width = frame.shape[:2]

        fourcc = cv2.VideoWriter_fourcc(
            *"mp4v"
        )

        video_writer = cv2.VideoWriter(
            video_path,
            fourcc,
            FPS,
            (width, height)
        )

    video_writer.write(frame)

    # Display output
    cv2.imshow(
        "Vehicle Trajectory Analysis",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        print("\nStopped by user.")
        break

    if (frame_index + 1) % 25 == 0:
        print(
            f"Processed {frame_index + 1} frames"
        )


# ==========================================
# 10. CLASSIFY VEHICLE MOVEMENT
# ==========================================





def classify_direction(points):

    if len(points) < MIN_POINTS:
        return "INSUFFICIENT DATA", 0.0

    points = np.asarray(points, dtype=float)

    # Smooth trajectory coordinates
    window = min(5, max(2, len(points) // 10))

    smoothed = np.array([
        np.mean(points[max(0, i - window + 1):i + 1], axis=0)
        for i in range(len(points))
    ])

    # Divide trajectory into three sections
    section = max(3, len(smoothed) // 5)

    start = np.mean(smoothed[:section], axis=0)
    middle = np.mean(
        smoothed[len(smoothed)//2 - section//2:
                 len(smoothed)//2 + section//2 + 1],
        axis=0
    )
    end = np.mean(smoothed[-section:], axis=0)

    first_vector = middle - start
    overall_vector = end - start

    first_magnitude = np.linalg.norm(first_vector)
    overall_magnitude = np.linalg.norm(overall_vector)

    if overall_magnitude < 15:
        return "STATIONARY / SLOW", 0.0

    if first_magnitude < 5:
        return "INSUFFICIENT DATA", 0.0

    cross = (
        first_vector[0] * overall_vector[1]
        - first_vector[1] * overall_vector[0]
    )

    dot = np.dot(first_vector, overall_vector)

    angle = math.degrees(math.atan2(cross, dot))

    if abs(angle) <= TURN_THRESHOLD:
        direction = "STRAIGHT"
    elif angle > 0:
        direction = "RIGHT"
    else:
        direction = "LEFT"

    return direction, round(angle, 2)



# ==========================================
# 11. SAVE TRAJECTORY CSV
# ==========================================

observations_path = os.path.join(
    OUTPUT_DIR,
    "vehicle_trajectory_points.csv"
)

with open(
    observations_path,
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow(
        [
            "Frame",
            "Vehicle_ID",
            "Vehicle_Class",
            "Center_X",
            "Center_Y"
        ]
    )

    writer.writerows(observation_data)


# ==========================================
# 12. SAVE MOVEMENT SUMMARY
# ==========================================

summary_path = os.path.join(
    OUTPUT_DIR,
    "vehicle_movement_summary.csv"
)

summary = []

for track_id, points in trajectories.items():

    direction, angle = classify_direction(points)

    start_x, start_y = points[0]

    end_x, end_y = points[-1]

    summary.append(
        [
            track_id,
            vehicle_classes[track_id],
            len(points),
            start_x,
            start_y,
            end_x,
            end_y,
            angle,
            direction
        ]
    )

with open(
    summary_path,
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow(
        [
            "Vehicle_ID",
            "Vehicle_Class",
            "Observations",
            "Start_X",
            "Start_Y",
            "End_X",
            "End_Y",
            "Turn_Angle",
            "Movement_Direction"
        ]
    )

    writer.writerows(summary)


# ==========================================
# 13. RELEASE RESOURCES
# ==========================================

if video_writer is not None:
    video_writer.release()

cv2.destroyAllWindows()


# ==========================================
# 14. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 45)
print(" VEHICLE TRAJECTORY ANALYSIS SUMMARY")
print("=" * 45)

print("Frames processed:", frame_index + 1)

print("Unique tracked vehicles:", len(trajectories))

print(
    "Trajectory observations:",
    len(observation_data)
)

print("\nMOVEMENT CLASSIFICATION")

for direction in [
    "LEFT",
    "RIGHT",
    "STRAIGHT",
    "INSUFFICIENT DATA"
]:

    count = sum(
        1 for item in summary
        if item[8] == direction
    )

    print(f"{direction}: {count}")

print("\nOUTPUT FILES")

print("Video:", video_path)

print("Trajectory points:", observations_path)

print("Movement summary:", summary_path)

print("\nSTEP 4 COMPLETED!")
