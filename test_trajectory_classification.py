
import pandas as pd
import numpy as np
import math

# Configuration
MIN_POINTS = 12
TURN_THRESHOLD = 35


def classify_direction(points):

    if len(points) < MIN_POINTS:
        return "INSUFFICIENT DATA", 0.0

    points = np.asarray(points, dtype=float)

    window = min(5, max(2, len(points) // 10))

    smoothed = np.array([
        np.mean(points[max(0, i - window + 1):i + 1], axis=0)
        for i in range(len(points))
    ])

    section = max(3, len(smoothed) // 5)

    start = np.mean(smoothed[:section], axis=0)

    middle_index = len(smoothed) // 2

    middle = np.mean(
        smoothed[
            middle_index - section // 2:
            middle_index + section // 2 + 1
        ],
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


# Load existing trajectory points
input_file = "output/trajectory/vehicle_trajectory_points.csv"

data = pd.read_csv(input_file)

results = []

for vehicle_id, group in data.groupby("Vehicle_ID"):

    points = group[["Center_X", "Center_Y"]].to_numpy()

    direction, angle = classify_direction(points)

    results.append({
        "Vehicle_ID": vehicle_id,
        "Vehicle_Class": group["Vehicle_Class"].iloc[0],
        "Observations": len(points),
        "Turn_Angle": angle,
        "Movement_Direction": direction
    })

result_df = pd.DataFrame(results)

print("\nMOVEMENT CLASSIFICATION TEST")
print("=" * 55)

print(result_df.to_string(index=False))

print("\nCLASSIFICATION SUMMARY")
print("=" * 55)

print(result_df["Movement_Direction"].value_counts())

# Check Vehicle 2
print("\nVEHICLE 2 CHECK")
print("=" * 55)

print(result_df[result_df["Vehicle_ID"].astype(str) == "2"].to_string(index=False))

# Save separate test output
output_file = "output/trajectory/vehicle_movement_test.csv"
result_df.to_csv(output_file, index=False)

print("\nTest results saved:", output_file)
