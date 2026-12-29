
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "output" / "four_way_analysis" / "four_road_frame_analysis.csv"

PREDICTION_FILE = BASE_DIR / "output" / "lstm_evaluation" / "lstm_test_predictions.csv"

OUTPUT_DIR = BASE_DIR / "output" / "lstm_evaluation"

data = pd.read_csv(DATA_FILE)
lstm_data = pd.read_csv(PREDICTION_FILE)

results = []

for road in ["ROAD_1", "ROAD_2", "ROAD_3", "ROAD_4"]:

    road_data = data[data["Road"] == road].copy()
    road_data = road_data.sort_values("Frame")
    road_data = road_data.drop_duplicates(
        subset=["Frame"], keep="last"
    ).reset_index(drop=True)

    split_index = int(len(road_data) * 0.80)

    test_data = road_data.iloc[split_index:].copy()

    previous_counts = (
        road_data["Vehicle_Count"]
        .iloc[split_index - 1:-1]
        .to_numpy(dtype=float)
    )

    training_mean = road_data["Vehicle_Count"].iloc[:split_index].mean()

    model_results = lstm_data[lstm_data["Road"] == road].copy()

    comparison = test_data[["Frame", "Vehicle_Count"]].merge(
        model_results[["Frame", "Predicted_Count"]],
        on="Frame",
        how="inner"
    )

    if len(comparison) != len(previous_counts):
        raise ValueError(
            f"Test records do not match for {road}"
        )

    actual = comparison["Vehicle_Count"].to_numpy(dtype=float)
    lstm_predictions = comparison["Predicted_Count"].to_numpy(dtype=float)

    # Baseline 1: previous frame vehicle count
    previous_mae = mean_absolute_error(actual, previous_counts)
    previous_rmse = np.sqrt(mean_squared_error(actual, previous_counts))

    # Baseline 2: mean vehicle count from training data
    mean_predictions = np.full(len(actual), training_mean)

    mean_mae = mean_absolute_error(actual, mean_predictions)
    mean_rmse = np.sqrt(mean_squared_error(actual, mean_predictions))

    # LSTM
    lstm_mae = mean_absolute_error(actual, lstm_predictions)
    lstm_rmse = np.sqrt(mean_squared_error(actual, lstm_predictions))

    results.append({
        "Road": road,
        "LSTM_MAE": round(lstm_mae, 4),
        "Previous_Frame_MAE": round(previous_mae, 4),
        "Training_Mean_MAE": round(mean_mae, 4),
        "LSTM_RMSE": round(lstm_rmse, 4),
        "Previous_Frame_RMSE": round(previous_rmse, 4),
        "Training_Mean_RMSE": round(mean_rmse, 4)
    })

result_df = pd.DataFrame(results)

output_file = OUTPUT_DIR / "lstm_baseline_comparison.csv"

result_df.to_csv(output_file, index=False)

print("\nLSTM VS BASELINE COMPARISON")
print("=" * 90)
print(result_df.to_string(index=False))

print("\nResults saved to:")
print(output_file)
