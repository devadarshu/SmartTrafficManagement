
import os
import glob
import csv
import json
import cv2
import numpy as np

from pathlib import Path
from ultralytics import YOLO


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset" / "drone_frames"

MODEL_PATH = BASE_DIR / "yolov8s.pt"

# If you use YOLOv8n instead, change the above line to:
# MODEL_PATH = BASE_DIR / "yolov8n.pt"

OUTPUT_DIR = BASE_DIR / "output" / "four_way_analysis"

ROI_FILE = OUTPUT_DIR / "four_road_regions.json"

ROAD_NAMES = [
    "ROAD_1",
    "ROAD_2",
    "ROAD_3",
    "ROAD_4"
]

VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

CONFIDENCE = 0.35
IMAGE_SIZE = 960

LOW_MAX = 5
MEDIUM_MAX = 10

IMAGE_EXTENSIONS = [
    "*.jpg",
    "*.jpeg",
    "*.png"
]


# =====================================================
# 2. LOAD DATASET IMAGES
# =====================================================

def load_images():

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_DIR}"
        )

    images = []

    for extension in IMAGE_EXTENSIONS:

        images.extend(
            glob.glob(
                str(DATASET_DIR / extension)
            )
        )

    images = sorted(images)

    if not images:
        raise FileNotFoundError(
            "No dataset images found!"
        )

    print("\nDataset loading successful!")
    print("Total images:", len(images))

    return images


# =====================================================
# 3. POLYGON CALIBRATION CLASS
# =====================================================

class RoadCalibration:

    def __init__(self, image, road_name):

        self.image = image.copy()

        self.road_name = road_name

        self.points = []

        self.cancelled = False

        self.window_name = (
            f"Select {road_name}"
        )

    # Mouse click event

    def mouse_callback(
        self,
        event,
        x,
        y,
        flags,
        param
    ):

        if event == cv2.EVENT_LBUTTONDOWN:

            self.points.append([x, y])

    # Draw selected points

    def draw(self):

        display = self.image.copy()

        for index, point in enumerate(self.points):

            cv2.circle(
                display,
                tuple(point),
                6,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                display,
                str(index + 1),
                (point[0] + 8, point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

        if len(self.points) >= 2:

            cv2.polylines(
                display,
                [
                    np.array(
                        self.points,
                        dtype=np.int32
                    )
                ],
                False,
                (255, 0, 0),
                2
            )

        if len(self.points) >= 3:

            overlay = display.copy()

            cv2.fillPoly(
                overlay,
                [
                    np.array(
                        self.points,
                        dtype=np.int32
                    )
                ],
                (0, 255, 0)
            )

            display = cv2.addWeighted(
                overlay,
                0.20,
                display,
                0.80,
                0
            )

        instructions = [
            f"{self.road_name}: Select road boundary points",
            "LEFT CLICK = Add point",
            "ENTER = Finish road",
            "R = Reset points",
            "BACKSPACE = Undo last point",
            "Q / ESC = Quit"
        ]

        y = 30

        for line in instructions:

            cv2.putText(
                display,
                line,
                (15, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            y += 27

        return display

    # Start calibration

    def select(self):

        cv2.namedWindow(
            self.window_name,
            cv2.WINDOW_NORMAL
        )

        cv2.resizeWindow(
            self.window_name,
            1200,
            750
        )

        cv2.setMouseCallback(
            self.window_name,
            self.mouse_callback
        )

        try:

            while True:

                cv2.imshow(
                    self.window_name,
                    self.draw()
                )

                key = cv2.waitKey(30) & 0xFF

                # Finish current road

                if key in (10, 13):

                    if len(self.points) >= 3:

                        break

                    print(
                        "Select at least 3 points!"
                    )

                # RESET CURRENT ROAD

                elif key in (
                    ord("r"),
                    ord("R")
                ):

                    self.points.clear()

                    print(
                        f"{self.road_name} reset successfully!"
                    )

                # UNDO LAST POINT

                elif key in (8, 127):

                    if self.points:

                        self.points.pop()

                # QUIT

                elif key in (
                    ord("q"),
                    ord("Q"),
                    27
                ):

                    self.cancelled = True

                    break

                # Handle window X button

                try:

                    visible = cv2.getWindowProperty(
                        self.window_name,
                        cv2.WND_PROP_VISIBLE
                    )

                    if visible < 1:

                        self.cancelled = True

                        break

                except cv2.error:

                    self.cancelled = True

                    break

        finally:

            try:

                cv2.destroyWindow(
                    self.window_name
                )

                cv2.waitKey(1)

            except cv2.error:

                pass

        if self.cancelled:

            return None

        return np.array(
            self.points,
            dtype=np.int32
        )


# =====================================================
# 4. CALIBRATE FOUR ROADS
# =====================================================

def calibrate_roads(first_frame):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if ROI_FILE.exists():

        answer = input(
            "\nSaved road regions found. "
            "Reuse them? (Y/N): "
        ).strip().lower()

        if answer in ("y", "yes", ""):

            with open(
                ROI_FILE,
                "r"
            ) as file:

                saved = json.load(file)

            return {
                road: np.array(
                    saved[road],
                    dtype=np.int32
                )
                for road in ROAD_NAMES
            }

    regions = {}

    print("\nFOUR ROAD CALIBRATION")
    print("-----------------------------")

    for road in ROAD_NAMES:

        print(f"\nSelect points for {road}")

        print(
            "Click at least 3 points around the road."
        )

        selector = RoadCalibration(
            first_frame,
            road
        )

        polygon = selector.select()

        if polygon is None:

            raise RuntimeError(
                "Calibration cancelled by user."
            )

        regions[road] = polygon

    # Save selected regions

    with open(
        ROI_FILE,
        "w"
    ) as file:

        json.dump(
            {
                road: polygon.tolist()
                for road, polygon in regions.items()
            },
            file,
            indent=4
        )

    print("\nFour road regions saved!")

    return regions


# =====================================================
# 5. CHECK VEHICLE REGION
# =====================================================

def get_vehicle_road(x, y, regions):

    for road, polygon in regions.items():

        result = cv2.pointPolygonTest(
            polygon.astype(np.float32),
            (float(x), float(y)),
            False
        )

        if result >= 0:

            return road

    return None


# =====================================================
# 6. TRAFFIC DENSITY CALCULATION
# =====================================================

def calculate_density(count):

    if count <= LOW_MAX:

        return "LOW"

    elif count <= MEDIUM_MAX:

        return "MEDIUM"

    else:

        return "HIGH"


# =====================================================
# 7. DRAW FOUR ROAD REGIONS
# =====================================================

def draw_regions(frame, regions):

    colors = [
        (0, 255, 0),
        (255, 100, 0),
        (0, 165, 255),
        (255, 0, 255)
    ]

    for index, road in enumerate(ROAD_NAMES):

        polygon = regions[road]

        color = colors[index]

        cv2.polylines(
            frame,
            [polygon],
            True,
            color,
            3
        )

        x, y = polygon[0]

        cv2.putText(
            frame,
            road,
            (int(x), int(y)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    return frame


# =====================================================
# 8. MAIN PROGRAM
# =====================================================

def main():

    print("=" * 55)

    print(
        " SMART TRAFFIC MANAGEMENT SYSTEM"
    )

    print(
        " FOUR-WAY VEHICLE COUNTING"
    )

    print("=" * 55)

    # Load images

    image_files = load_images()

    # Check YOLO model

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Place yolov8s.pt in your project folder "
            "or change MODEL_PATH."
        )

    # Read first image

    first_frame = cv2.imread(
        image_files[0]
    )

    if first_frame is None:

        raise RuntimeError(
            "Unable to read first dataset image."
        )

    # Calibrate roads

    regions = calibrate_roads(
        first_frame
    )

    # Save preview

    preview = draw_regions(
        first_frame.copy(),
        regions
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    preview_path = (
        OUTPUT_DIR /
        "four_road_roi_preview.jpg"
    )

    cv2.imwrite(
        str(preview_path),
        preview
    )

    # Load YOLO

    print("\nLoading YOLO model...")

    model = YOLO(
        str(MODEL_PATH)
    )

    print("YOLO model loaded successfully!")

    # Initialize tracking data

    unique_ids = {
        road: set()
        for road in ROAD_NAMES
    }

    frame_rows = []

    processed_frames = 0

    stopped = False

    # =================================================
    # 9. PROCESS EACH DATASET IMAGE
    # =================================================

    print("\nStarting four-way vehicle analysis...")

    for frame_index, image_path in enumerate(
        image_files
    ):

        frame = cv2.imread(
            image_path
        )

        if frame is None:

            continue

        # YOLO + ByteTrack

        result = model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(VEHICLE_CLASSES.keys()),
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            verbose=False
        )[0]

        # Initialize road counts

        road_counts = {
            road: 0
            for road in ROAD_NAMES
        }

        class_counts = {
            road: {
                name: 0
                for name in VEHICLE_CLASSES.values()
            }
            for road in ROAD_NAMES
        }

        # Read detections

        if (
            result.boxes is not None
            and len(result.boxes) > 0
        ):

            boxes = (
                result.boxes.xyxy.cpu().numpy()
            )

            classes = (
                result.boxes.cls.cpu().numpy().astype(int)
            )

            scores = (
                result.boxes.conf.cpu().numpy()
            )

            if result.boxes.id is not None:

                ids = (
                    result.boxes.id.cpu().numpy().astype(int)
                )

            else:

                ids = np.full(
                    len(boxes),
                    -1,
                    dtype=int
                )

            for box, class_id, score, track_id in zip(
                boxes,
                classes,
                scores,
                ids
            ):

                if class_id not in VEHICLE_CLASSES:

                    continue

                x1, y1, x2, y2 = box.astype(int)

                center_x = (x1 + x2) // 2

                center_y = (y1 + y2) // 2

                # Assign vehicle to road

                road = get_vehicle_road(
                    center_x,
                    center_y,
                    regions
                )

                if road is None:

                    continue

                road_counts[road] += 1

                vehicle_class = (
                    VEHICLE_CLASSES[class_id]
                )

                class_counts[road][
                    vehicle_class
                ] += 1

                if track_id >= 0:

                    unique_ids[road].add(
                        int(track_id)
                    )

                # Draw detection

                label = (
                    f"{vehicle_class} "
                    f"{score:.2f}"
                )

                if track_id >= 0:

                    label += f" ID:{track_id}"

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

        processed_frames += 1

        # Save individual frame data

        for road in ROAD_NAMES:

            count = road_counts[road]

            density = calculate_density(
                count
            )

            row = {
                "Frame": frame_index + 1,
                "Image": os.path.basename(image_path),
                "Road": road,
                "Vehicle_Count": count,
                "Density": density
            }

            for name in VEHICLE_CLASSES.values():

                row[name] = class_counts[road][name]

            frame_rows.append(row)

        # =================================================
        # 10. DISPLAY LIVE RESULTS
        # =================================================

        display = draw_regions(
            frame.copy(),
            regions
        )

        lines = [
            f"Frame: {processed_frames}"
        ]

        for road in ROAD_NAMES:

            count = road_counts[road]

            density = calculate_density(
                count
            )

            lines.append(
                f"{road}: {count} vehicles - {density}"
            )

        panel_height = 30 + len(lines) * 27

        cv2.rectangle(
            display,
            (5, 5),
            (430, panel_height),
            (0, 0, 0),
            -1
        )

        y = 30

        for line in lines:

            cv2.putText(
                display,
                line,
                (15, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            y += 27

        cv2.imshow(
            "FOUR WAY TRAFFIC ANALYSIS",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key in (
            ord("q"),
            ord("Q"),
            27
        ):

            stopped = True

            break

        if key == ord(" "):

            print(
                "Paused. Press SPACE to continue."
            )

            while True:

                pause_key = cv2.waitKey(0) & 0xFF

                if pause_key == ord(" "):

                    break

                if pause_key in (
                    ord("q"),
                    ord("Q"),
                    27
                ):

                    stopped = True

                    break

            if stopped:

                break

        if processed_frames % 100 == 0:

            print(
                f"Processed {processed_frames} frames"
            )

    cv2.destroyAllWindows()

    # =================================================
    # 11. SAVE FRAME ANALYSIS CSV
    # =================================================

    frame_csv = (
        OUTPUT_DIR /
        "four_road_frame_analysis.csv"
    )

    if frame_rows:

        with open(
            frame_csv,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(frame_rows[0].keys())
            )

            writer.writeheader()

            writer.writerows(frame_rows)

    # =================================================
    # 12. GENERATE ROAD SUMMARY
    # =================================================

    summary_rows = []

    for road in ROAD_NAMES:

        counts = [
            row["Vehicle_Count"]
            for row in frame_rows
            if row["Road"] == road
        ]

        average = (
            sum(counts) / len(counts)
            if counts else 0
        )

        peak = (
            max(counts)
            if counts else 0
        )

        summary_rows.append({

            "Road": road,

            "Unique_Vehicles": len(
                unique_ids[road]
            ),

            "Average_Vehicles": round(
                average,
                2
            ),

            "Peak_Vehicles": peak,

            "Traffic_Density": calculate_density(
                peak
            )
        })

    summary_csv = (
        OUTPUT_DIR /
        "four_road_traffic_summary.csv"
    )

    with open(
        summary_csv,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        fields = [
            "Road",
            "Unique_Vehicles",
            "Average_Vehicles",
            "Peak_Vehicles",
            "Traffic_Density"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(summary_rows)

    # =================================================
    # 13. FINAL OUTPUT
    # =================================================

    print("\n")
    print("=" * 55)

    print(
        " FOUR-WAY TRAFFIC ANALYSIS RESULTS"
    )

    print("=" * 55)

    for item in summary_rows:

        print("\n", item["Road"])

        print(
            "Unique Vehicles:",
            item["Unique_Vehicles"]
        )

        print(
            "Average Vehicles:",
            item["Average_Vehicles"]
        )

        print(
            "Peak Vehicles:",
            item["Peak_Vehicles"]
        )

        print(
            "Traffic Density:",
            item["Traffic_Density"]
        )

    print("\nFrames processed:", processed_frames)

    if stopped:

        print("Processing stopped by user.")

    else:

        print("Dataset processing completed.")

    print("\nOUTPUT FILES")

    print(preview_path)

    print(frame_csv)

    print(summary_csv)

    print(ROI_FILE)

    print("\nSTEP 5 COMPLETED SUCCESSFULLY!")


# =====================================================
# 14. RUN PROGRAM
# =====================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print("\nProgram stopped.")

        cv2.destroyAllWindows()

    except Exception as error:

        cv2.destroyAllWindows()

        print("\nERROR:", error)
