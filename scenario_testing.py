
import pandas as pd
from pathlib import Path

from dynamic_signal_optimization import optimize_signals


# -----------------------------------------
# 1. CONFIGURATION
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "output" / "scenario_testing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------
# 2. TEST SCENARIOS
# -----------------------------------------

SCENARIOS = {
    "LOW": {
        "ROAD_1": 2,
        "ROAD_2": 3,
        "ROAD_3": 1,
        "ROAD_4": 0
    },

    "MEDIUM": {
        "ROAD_1": 8,
        "ROAD_2": 12,
        "ROAD_3": 6,
        "ROAD_4": 9
    },

    "HIGH": {
        "ROAD_1": 20,
        "ROAD_2": 25,
        "ROAD_3": 18,
        "ROAD_4": 22
    }
}


def calculate_density(count):

    if count <= 5:
        return "LOW"

    elif count <= 15:
        return "MEDIUM"

    return "HIGH"


# -----------------------------------------
# 3. RUN SCENARIO TESTS
# -----------------------------------------

all_results = []

for scenario_name, road_counts in SCENARIOS.items():

    print("\n" + "=" * 55)
    print(f"{scenario_name} TRAFFIC SCENARIO")
    print("=" * 55)

    input_data = pd.DataFrame([
        {
            "Road": road,
            "Predicted_Next_Count": count,
            "Predicted_Density": calculate_density(count)
        }
        for road, count in road_counts.items()
    ])

    # Optimizer returns a list of dictionaries
    result = optimize_signals(input_data)

    # Convert list into DataFrame
    result_df = pd.DataFrame(result)

    # Add scenario name
    result_df.insert(0, "Scenario", scenario_name)

    print(result_df.to_string(index=False))

    all_results.append(result_df)


# -----------------------------------------
# 4. SAVE RESULTS
# -----------------------------------------

final_results = pd.concat(
    all_results,
    ignore_index=True
)

output_file = OUTPUT_DIR / "traffic_scenario_results.csv"

final_results.to_csv(output_file, index=False)

print("\n" + "=" * 55)
print("ALL SCENARIO TESTS COMPLETED")
print("=" * 55)

print(f"\nResults saved to:\n{output_file}")
