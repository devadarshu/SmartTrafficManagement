
import cv2
import re
from pathlib import Path

# ==========================================
# STEP 1: DRONE DATASET CONFIGURATION
# ==========================================

DATASET_PATH = Path(
    r"C:\Users\asus\Desktop\SmartTrafficManagement\dataset\drone_frames"
)

IMAGE_EXTENSIONS = ["*.jpg", "*.jpeg", "*.png"]

# ==========================================
# LOAD ALL DATASET IMAGES
# ==========================================

image_files = []

for extension in IMAGE_EXTENSIONS:
    image_files.extend(DATASET_PATH.rglob(extension))

# Natural sorting: 1, 2, 10 instead of 1, 10, 2
def natural_sort_key(path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]

image_files = sorted(image_files, key=natural_sort_key)

print("======================================")
print(" SMART TRAFFIC - DATASET LOADING")
print("======================================")

print("Dataset folder:", DATASET_PATH)
print("Total images found:", len(image_files))

if not DATASET_PATH.exists():
    print("ERROR: Dataset folder does not exist!")
    exit()

if len(image_files) == 0:
    print("ERROR: No images found!")
    print("Please check your dataset folder.")
    exit()

# ==========================================
# DISPLAY DATASET AS A VIDEO FEED
# ==========================================

cv2.namedWindow("Drone Traffic Dataset", cv2.WINDOW_NORMAL)

index = 0
total_images = len(image_files)

print("\nStarting dataset playback...")
print("Press Q to quit.")
print("Press SPACE to pause/resume.")

paused = False

while index < total_images:

    if not paused:

        image_path = image_files[index]

        frame = cv2.imread(str(image_path))

        if frame is None:
            print("Could not read:", image_path)
            index += 1
            continue

        height, width = frame.shape[:2]

        # Resize for display while maintaining aspect ratio
        scale = min(1100 / width, 700 / height, 1.0)

        display_frame = cv2.resize(
            frame,
            (int(width * scale), int(height * scale))
        )

        # Display information
        cv2.putText(
            display_frame,
            f"Frame: {index + 1}/{total_images}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display_frame,
            image_path.name,
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        cv2.imshow("Drone Traffic Dataset", display_frame)

        index += 1

    key = cv2.waitKey(30) & 0xFF

    if key == ord("q"):
        break

    elif key == ord(" "):
        paused = not paused

# ==========================================
# CLOSE WINDOW
# ==========================================

cv2.destroyAllWindows()

print("\nDataset playback completed.")
print("Images processed:", index)
