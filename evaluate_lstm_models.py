
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =========================================
# 1. CONFIGURATION
# =========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = (
    BASE_DIR
    / "output"
    / "four_way_analysis"
    / "four_road_frame_analysis.csv"
)

MODEL_DIR = (
    BASE_DIR
    / "output"
    / "congestion_prediction"
)

OUTPUT_DIR = (
    BASE_DIR
    / "output"
    / "lstm_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ROADS = ["ROAD_1", "ROAD_2", "ROAD_3", "ROAD_4"]

FEATURES = ["Car", "Motorcycle", "Bus", "Truck"]

SEQUENCE_LENGTH = 10

TRAIN_RATIO = 0.80


# =========================================
# 2. LOAD HISTORICAL DATA
# =========================================

print("\n========================================")
print("LSTM MODEL EVALUATION")
print("========================================")

data = pd.read_csv(DATA_FILE)

all_metrics = []
all_predictions = []


# =========================================
# 3. EVALUATE EACH ROAD
# =========================================

for road in ROADS:

    print("\n----------------------------------------")
    print("Evaluating:", road)
    print("----------------------------------------")

    road_data = data[
        data["Road"] == road
    ].sort_values("Frame").copy()

    road_data = road_data.drop_duplicates(
        subset=["Frame"],
        keep="last"
    )

    raw_features = road_data[
        FEATURES
    ].values.astype(float)

    raw_targets = road_data[
        "Vehicle_Count"
    ].values.astype(float)

    split_index = int(
        len(road_data) * TRAIN_RATIO
    )

    train_end = split_index - SEQUENCE_LENGTH

    if train_end <= 0 or train_end >= len(road_data) - SEQUENCE_LENGTH:
        raise ValueError(
            f"Insufficient testing data for {road}"
        )

    # Load existing scalers
    feature_scaler = joblib.load(
        MODEL_DIR / f"{road}_feature_scaler.pkl"
    )

    target_scaler = joblib.load(
        MODEL_DIR / f"{road}_target_scaler.pkl"
    )

    # Scale using the original fitted scalers
    scaled_features = feature_scaler.transform(
        raw_features
    )

    scaled_targets = target_scaler.transform(
        raw_targets.reshape(-1, 1)
    ).flatten()

    # Recreate sequences exactly as training did
    X = []
    y = []

    for i in range(
        len(scaled_features) - SEQUENCE_LENGTH
    ):

        X.append(
            scaled_features[
                i:i + SEQUENCE_LENGTH
            ]
        )

        y.append(
            scaled_targets[
                i + SEQUENCE_LENGTH
            ]
        )

    X = np.array(X)
    y = np.array(y)

    # Use the original time-based test split
    X_test = X[train_end:]
    y_test = y[train_end:]

    # Load existing trained model
    model = load_model(
        MODEL_DIR / f"{road}_lstm.keras"
    )

    # Predict test data
    predictions = model.predict(
        X_test,
        verbose=0
    )

    # Convert values back to vehicle counts
    actual_counts = target_scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).flatten()

    predicted_counts = target_scaler.inverse_transform(
        predictions
    ).flatten()

    # Calculate evaluation metrics
    mae = mean_absolute_error(
        actual_counts,
        predicted_counts
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_counts,
            predicted_counts
        )
    )

    # Calculate R2 only as an additional diagnostic
    if len(actual_counts) > 1 and np.var(actual_counts) > 0:
        r2 = 1 - (
            np.sum((actual_counts - predicted_counts) ** 2)
            / np.sum((actual_counts - np.mean(actual_counts)) ** 2)
        )
    else:
        r2 = np.nan

    print(f"Test records: {len(actual_counts)}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}" if not np.isnan(r2) else "R2: Not defined")

    # Save individual prediction results
    test_frames = road_data["Frame"].values[split_index:]

    prediction_df = pd.DataFrame({
        "Road": road,
        "Frame": test_frames,
        "Actual_Count": actual_counts,
        "Predicted_Count": predicted_counts,
        "Absolute_Error": np.abs(
            actual_counts - predicted_counts
        )
    })

    all_predictions.append(prediction_df)

    # Save metrics
    all_metrics.append({
        "Road": road,
        "Test_Records": len(actual_counts),
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4),
        "R2": round(float(r2), 4) if not np.isnan(r2) else np.nan
    })

    # =====================================
    # 4. GENERATE GRAPH
    # =====================================

    plt.figure(figsize=(12, 5))

    plt.plot(
        test_frames,
        actual_counts,
        label="Actual Vehicle Count"
    )

    plt.plot(
        test_frames,
        predicted_counts,
        label="Predicted Vehicle Count"
    )

    plt.title(
        f"{road} - Actual vs Predicted Traffic"
    )

    plt.xlabel("Frame Number")
    plt.ylabel("Vehicle Count")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    graph_file = OUTPUT_DIR / f"{road}_prediction_graph.png"

    plt.savefig(
        graph_file,
        dpi=300
    )

    plt.close()

    print("Graph saved:", graph_file.name)


# =========================================
# 5. SAVE ALL RESULTS
# =========================================

metrics_df = pd.DataFrame(all_metrics)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

metrics_file = OUTPUT_DIR / "lstm_evaluation_metrics.csv"

predictions_file = OUTPUT_DIR / "lstm_test_predictions.csv"

metrics_df.to_csv(
    metrics_file,
    index=False
)

predictions_df.to_csv(
    predictions_file,
    index=False
)


# =========================================
# 6. FINAL SUMMARY
# =========================================

print("\n========================================")
print("FINAL LSTM EVALUATION SUMMARY")
print("========================================")

print(metrics_df.to_string(index=False))

print("\nEvaluation completed successfully.")

print("\nSaved files:")
print(metrics_file)
print(predictions_file)
print(OUTPUT_DIR)
