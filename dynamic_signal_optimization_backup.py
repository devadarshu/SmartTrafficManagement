
import pandas as pd
import json
from pathlib import Path

# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "output"
    / "congestion_prediction"
    / "predicted_traffic_results.csv"
)

OUTPUT_DIR = BASE_DIR / "output" / "signal_optimization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "dynamic_signal_timings.csv"
OUTPUT_JSON = OUTPUT_DIR / "dynamic_signal_timings.json"

# -----------------------------------------
# 2. SIGNAL SETTINGS
# -----------------------------------------

TOTAL_GREEN_BUDGET = 60
MIN_GREEN = 10
MAX_GREEN = 30
YELLOW_TIME = 5

ROAD_NAMES = [
    "ROAD_1",
    "ROAD_2",
    "ROAD_3",
    "ROAD_4"
]


# -----------------------------------------
# 3. LOAD LSTM PREDICTIONS
# -----------------------------------------

def load_predictions():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    required = [
        "Road",
        "Predicted_Next_Count",
        "Predicted_Density"
    ]

    for col in required:
        if col not in data.columns:
            raise ValueError(f"Missing column: {col}")

    data = data.drop_duplicates(
        subset=["Road"],
        keep="last"
    )

    data["Predicted_Next_Count"] = pd.to_numeric(
        data["Predicted_Next_Count"],
        errors="coerce"
    ).fillna(0).clip(lower=0)

    data = data.set_index("Road")

    missing_roads = [
        road for road in ROAD_NAMES
        if road not in data.index
    ]

    if missing_roads:
        raise ValueError(
            f"Missing road predictions: {missing_roads}"
        )

    data = data.loc[ROAD_NAMES].reset_index()

    print("\nLSTM predictions loaded successfully.")

    return data


# -----------------------------------------
# 4. CALCULATE GREEN SIGNAL TIME
# -----------------------------------------

def calculate_green_times(counts):

    road_count = len(counts)

    remaining_green = (
        TOTAL_GREEN_BUDGET
        - road_count * MIN_GREEN
    )

    if remaining_green < 0:
        raise ValueError(
            "Green-time budget is too small."
        )

    total_vehicles = sum(counts)

    if total_vehicles == 0:

        extra_times = [
            remaining_green / road_count
        ] * road_count

    else:

        extra_times = [
            remaining_green * count / total_vehicles
            for count in counts
        ]

    # Distribute integer seconds using largest remainder.
    floors = [
        int(value)
        for value in extra_times
    ]

    green_times = [
        MIN_GREEN + value
        for value in floors
    ]

    seconds_left = (
        TOTAL_GREEN_BUDGET - sum(green_times)
    )

    remainders = [
        extra_times[i] - floors[i]
        for i in range(road_count)
    ]

    order = sorted(
        range(road_count),
        key=lambda i: remainders[i],
        reverse=True
    )

    for i in order[:seconds_left]:
        green_times[i] += 1

    # Enforce the maximum green limit.
    # If a road reaches the maximum, redistribute
    # its excess among roads that have available capacity.
    while True:

        excess = sum(
            max(0, value - MAX_GREEN)
            for value in green_times
        )

        if excess == 0:
            break

        for i in range(road_count):

            if green_times[i] > MAX_GREEN:
                available = green_times[i] - MAX_GREEN
                green_times[i] = MAX_GREEN

                for j in range(road_count):

                    if excess <= 0:
                        break

                    capacity = MAX_GREEN - green_times[j]

                    if capacity > 0 and i != j:
                        add = min(capacity, excess)
                        green_times[j] += add
                        excess -= add

                if excess > 0:
                    raise ValueError(
                        "Unable to distribute green time."
                    )

    if sum(green_times) != TOTAL_GREEN_BUDGET:
        raise ValueError("Green-time total is incorrect.")

    return green_times


# -----------------------------------------
# 5. GENERATE SIGNAL TIMINGS
# -----------------------------------------

def optimize_signals(data):

    counts = data[
        "Predicted_Next_Count"
    ].tolist()

    green_times = calculate_green_times(counts)

    total_cycle = (
        sum(green_times)
        + len(ROAD_NAMES) * YELLOW_TIME
    )

    results = []

    for i, road in enumerate(ROAD_NAMES):

        green = green_times[i]
        yellow = YELLOW_TIME

        red = total_cycle - green - yellow

        results.append({
            "Road": road,
            "Predicted_Vehicles": int(counts[i]),
            "Predicted_Density": data.iloc[i][
                "Predicted_Density"
            ],
            "Green_Time_Seconds": green,
            "Yellow_Time_Seconds": yellow,
            "Red_Time_Seconds": red,
            "Total_Cycle_Seconds": total_cycle
        })

    return results


# -----------------------------------------
# 6. DISPLAY AND SAVE RESULTS
# -----------------------------------------

def main():

    print("\n======================================")
    print(" DYNAMIC TRAFFIC SIGNAL OPTIMIZATION")
    print("======================================")

    data = load_predictions()

    results = optimize_signals(data)

    result_df = pd.DataFrame(results)

    print("\nDYNAMIC SIGNAL TIMINGS")
    print("--------------------------------------")

    print(
        result_df.to_string(index=False)
    )

    result_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nGreen-time budget:",
          TOTAL_GREEN_BUDGET, "seconds")

    print("Yellow time per road:",
          YELLOW_TIME, "seconds")

    print("Total signal cycle:",
          results[0]["Total_Cycle_Seconds"],
          "seconds")

    print("\nFiles saved successfully:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)


if __name__ == "__main__":
    main()
