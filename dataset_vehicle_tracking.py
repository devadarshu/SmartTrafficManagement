
import os
import glob
import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR, "dataset", "drone_frames"
)

MODEL_PATH = os.path.join(BASE_DIR, "yolov8s.pt")

# Process only 200 frames initially
MAX_FRAMES = 200

# ==========================================
# 2. LOAD YOLO MODEL
# ==========================================

print("=" * 45)
print(" SMART TRAFFIC - DEEPSORT TRACKING")
print("=" * 45)

print("\nLoading YOLOv8s model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("yolov8s.pt not found!")

model = YOLO(MODEL_PATH)

print("YOLOv8s loaded successfully!")

# ==========================================
# 3. INITIALIZE DEEPSORT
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
# 4. LOAD DATASET IMAGES
# ==========================================

image_files = []

for extension in ["*.jpg", "*.jpeg", "*.png"]:
    image_files.extend(
        glob.glob(os.path.join(DATASET_PATH, extension))
    )

image_files.sort()

if not image_files:
    raise FileNotFoundError("No dataset images found!")

image_files = image_files[:MAX_FRAMES]

print("\nTotal images selected:", len(image_files))

# ==========================================
# 5. VEHICLE TRACKING VARIABLES
# ==========================================

unique_vehicle_ids = set()

class_vehicle_ids = {
    "car": set(),
    "motorcycle": set(),
    "bus": set(),
    "truck": set()
}

frames_processed = 0

# ==========================================
# 6. PROCESS EACH IMAGE
# ==========================================

cv2.namedWindow(
    "Smart Traffic - DeepSORT Tracking",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "Smart Traffic - DeepSORT Tracking",
    1100, 700
)

for image_path in image_files:

    frame = cv2.imread(image_path)

    if frame is None:
        continue

    frames_processed += 1

    # ======================================
    # YOLO VEHICLE DETECTION
    # ======================================

    results = model.predict(
        frame,
        conf=0.25,
        imgsz=1280,
        iou=0.45,
        verbose=False
    )

    detections = []

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])

            class_name = model.names[class_id]

            if class_name not in [
                "car", "motorcycle", "bus", "truck"
            ]:
                continue

            confidence = float(box.conf[0])

            x1, y1, x2, y2 = map(
                float, box.xyxy[0].tolist()
            )

            width = x2 - x1
            height = y2 - y1

            # DeepSORT format:
            # ([left, top, width, height], confidence, class)

            detections.append(
                (
                    [x1, y1, width, height],
                    confidence,
                    class_name
                )
            )

    # ======================================
    # DEEPSORT TRACKING
    # ======================================

    tracks = tracker.update_tracks(
        detections,
        frame=frame
    )

    # ======================================
    # DRAW TRACKING BOXES AND IDs
    # ======================================

    for track in tracks:

        if not track.is_confirmed():
            continue

        track_id = str(track.track_id)

        track_box = track.to_ltrb()

        x1, y1, x2, y2 = map(
            int, track_box
        )

        class_name = track.get_det_class()

        if class_name not in class_vehicle_ids:
            continue

        # Count each unique ID only once
        unique_vehicle_ids.add(track_id)

        class_vehicle_ids[class_name].add(track_id)

        # Draw tracking box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Display vehicle ID
        label = f"{class_name.upper()} ID: {track_id}"

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # ======================================
    # DISPLAY LIVE TRACKING SUMMARY
    # ======================================

    cv2.putText(
        frame,
        f"Frames: {frames_processed}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Unique Vehicles: {len(unique_vehicle_ids)}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.imshow(
        "Smart Traffic - DeepSORT Tracking",
        frame
    )

    print(
        f"Frame {frames_processed}: "
        f"Current tracks = {len(tracks)}, "
        f"Unique IDs = {len(unique_vehicle_ids)}"
    )

    key = cv2.waitKey(30) & 0xFF

    if key == ord("q"):
        print("\nTracking stopped by user.")
        break

# ==========================================
# 7. FINAL TRACKING SUMMARY
# ==========================================

print("\n" + "=" * 45)
print(" DEEPSORT TRACKING SUMMARY")
print("=" * 45)

print("Frames processed:", frames_processed)

print(
    "Unique vehicles tracked:",
    len(unique_vehicle_ids)
)

for vehicle_class, ids in class_vehicle_ids.items():

    print(
        f"Unique {vehicle_class} IDs:",
        len(ids)
    )

print("\nStep 3 completed!")

cv2.destroyAllWindows()
