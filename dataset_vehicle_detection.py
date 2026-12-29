
import cv2
import re
from pathlib import Path
from ultralytics import YOLO

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATASET_PATH = Path(
    r"C:\Users\asus\Desktop\SmartTrafficManagement\dataset\drone_frames"
)

MODEL_PATH = Path("yolov8s.pt")

# Detection settings
CONFIDENCE = 0.25
IMAGE_SIZE = 1280

# Test only first 200 images initially
MAX_FRAMES = 200

# COCO vehicle class IDs
VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# ==========================================
# 2. LOAD YOLO MODEL
# ==========================================

print("Loading YOLOv8 model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = YOLO(str(MODEL_PATH))

print("YOLOv8 model loaded successfully!")

# ==========================================
# 3. LOAD DATASET IMAGES
# ==========================================

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}"
    )

image_files = []

for extension in ["*.jpg", "*.jpeg", "*.png"]:
    image_files.extend(DATASET_PATH.rglob(extension))


def natural_sort_key(path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


image_files = sorted(image_files, key=natural_sort_key)

if not image_files:
    raise ValueError("No dataset images found!")

if MAX_FRAMES is not None:
    image_files = image_files[:MAX_FRAMES]

print("Total images selected:", len(image_files))

# ==========================================
# 4. VEHICLE DETECTION
# ==========================================

cv2.namedWindow(
    "YOLOv8 Vehicle Detection",
    cv2.WINDOW_NORMAL
)

frame_number = 0

total_detections = {
    "Car": 0,
    "Motorcycle": 0,
    "Bus": 0,
    "Truck": 0
}

try:

    for image_path in image_files:

        frame = cv2.imread(str(image_path))

        if frame is None:
            print("Skipping unreadable image:", image_path.name)
            continue

        frame_number += 1

        # Run YOLO detection
        results = model.predict(
            source=frame,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            iou=0.45,
            classes=list(VEHICLE_CLASSES.keys()),
            verbose=False
        )

        result = results[0]

        # Frame-wise vehicle counts
        frame_counts = {
            "Car": 0,
            "Motorcycle": 0,
            "Bus": 0,
            "Truck": 0
        }

        # ==================================
        # 5. DRAW DETECTION BOXES
        # ==================================

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0])

                if class_id not in VEHICLE_CLASSES:
                    continue

                class_name = VEHICLE_CLASSES[class_id]

                confidence = float(box.conf[0])

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                frame_counts[class_name] += 1
                total_detections[class_name] += 1

                # Bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                # Label
                label = (
                    f"{class_name} {confidence:.2f}"
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

        # ==================================
        # 6. CALCULATE FRAME TOTAL
        # ==================================

        vehicle_count = sum(frame_counts.values())

        # Display information
        cv2.putText(
            frame,
            f"Vehicles: {vehicle_count}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Cars: {frame_counts['Car']}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Motorcycles: {frame_counts['Motorcycle']}",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Buses: {frame_counts['Bus']}",
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Trucks: {frame_counts['Truck']}",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        # Display frame
        cv2.imshow(
            "YOLOv8 Vehicle Detection",
            frame
        )

        # Print terminal information
        print(
            f"Frame {frame_number}: "
            f"Cars={frame_counts['Car']}, "
            f"Motorcycles={frame_counts['Motorcycle']}, "
            f"Buses={frame_counts['Bus']}, "
            f"Trucks={frame_counts['Truck']}, "
            f"Total={vehicle_count}"
        )

        # Press Q to quit
        if cv2.waitKey(30) & 0xFF == ord("q"):
            print("Detection stopped by user.")
            break

finally:

    cv2.destroyAllWindows()

# ==========================================
# 7. FINAL DETECTION SUMMARY
# ==========================================

print("\n======================================")
print(" VEHICLE DETECTION SUMMARY")
print("======================================")

print("Frames processed:", frame_number)

print("Total car detections:", total_detections["Car"])
print("Total motorcycle detections:", total_detections["Motorcycle"])
print("Total bus detections:", total_detections["Bus"])
print("Total truck detections:", total_detections["Truck"])

print(
    "Total detections across frames:",
    sum(total_detections.values())
)

print("\nStep 2 completed!")
