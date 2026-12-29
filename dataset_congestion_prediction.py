
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

import tensorflow as tf
import joblib


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

CSV_FILE = (
    BASE_DIR
    / "output"
    / "four_way_analysis"
    / "four_road_frame_analysis.csv"
)

OUTPUT_DIR = BASE_DIR / "output" / "congestion_prediction"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEQUENCE_LENGTH = 10
EPOCHS = 20
BATCH_SIZE = 32

ROAD_NAMES = [
    "ROAD_1",
    "ROAD_2",
    "ROAD_3",
    "ROAD_4"
]

FEATURES = [
    "Car",
    "Motorcycle",
    "Bus",
    "Truck"
]

np.random.seed(42)
tf.random.set_seed(42)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

def load_dataset():

    if not CSV_FILE.exists():
        raise FileNotFoundError(
            f"CSV file not found: {CSV_FILE}"
        )

    data = pd.read_csv(CSV_FILE)

    required_columns = [
        "Frame",
        "Road",
        "Vehicle_Count",
        "Car",
        "Motorcycle",
        "Bus",
        "Truck"
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Missing CSV column: {column}"
            )

    data["Frame"] = pd.to_numeric(
        data["Frame"], errors="coerce"
    )

    for column in ["Vehicle_Count"] + FEATURES:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    data = data.dropna(
        subset=["Frame", "Road"]
    )

    data[["Vehicle_Count"] + FEATURES] = (
        data[["Vehicle_Count"] + FEATURES].fillna(0)
    )

    data = data.sort_values(
        ["Road", "Frame"]
    )

    print("\nDataset loaded successfully!")
    print("Total records:", len(data))

    print("\nRecords per road:")
    print(data["Road"].value_counts())

    return data


# --------------------------------------------------
# 3. CREATE SEQUENCES FOR LSTM
# --------------------------------------------------

def create_sequences(features, targets, sequence_length):

    X = []
    y = []

    for i in range(sequence_length, len(features)):

        X.append(
            features[i - sequence_length:i]
        )

        y.append(
            targets[i]
        )

    return np.array(X), np.array(y)


# --------------------------------------------------
# 4. CLASSIFY PREDICTED TRAFFIC DENSITY
# --------------------------------------------------

def get_density(vehicle_count):

    if vehicle_count <= 5:
        return "LOW"

    elif vehicle_count <= 15:
        return "MEDIUM"

    else:
        return "HIGH"


# --------------------------------------------------
# 5. TRAIN MODEL FOR EACH ROAD
# --------------------------------------------------

def train_road_model(data, road_name):

    road_data = data[
        data["Road"] == road_name
    ].sort_values("Frame").copy()

    road_data = road_data.drop_duplicates(
        subset=["Frame"],
        keep="last"
    )

    if len(road_data) <= SEQUENCE_LENGTH + 5:

        print(
            f"\nNot enough records for {road_name}"
        )

        return None

    raw_features = road_data[
        FEATURES
    ].values.astype(float)

    raw_targets = road_data[
        "Vehicle_Count"
    ].values.astype(float)

    split_index = int(len(road_data) * 0.80)

    if split_index <= SEQUENCE_LENGTH:
        print(f"Not enough training data for {road_name}")
        return None

    # Fit scalers only on training data
    feature_scaler = MinMaxScaler()

    target_scaler = MinMaxScaler()

    feature_scaler.fit(
        raw_features[:split_index]
    )

    target_scaler.fit(
        raw_targets[:split_index].reshape(-1, 1)
    )

    scaled_features = feature_scaler.transform(
        raw_features
    )

    scaled_targets = target_scaler.transform(
        raw_targets.reshape(-1, 1)
    ).flatten()

    X, y = create_sequences(
        scaled_features,
        scaled_targets,
        SEQUENCE_LENGTH
    )

    # The target for sequence i is at original row i + SEQUENCE_LENGTH.
    train_end = split_index - SEQUENCE_LENGTH

    X_train = X[:train_end]
    y_train = y[:train_end]

    X_test = X[train_end:]
    y_test = y[train_end:]

    if len(X_train) == 0 or len(X_test) == 0:
        print(f"Training/testing split failed for {road_name}")
        return None

    # --------------------------------------------------
    # LSTM MODEL
    # --------------------------------------------------

    model = Sequential([
        Input(
            shape=(SEQUENCE_LENGTH, len(FEATURES))
        ),

        LSTM(
            64,
            return_sequences=True
        ),

        Dropout(0.2),

        LSTM(32),

        Dropout(0.2),

        Dense(16, activation="relu"),

        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
        metrics=["mae"]
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    print("\n----------------------------------")
    print("Training:", road_name)
    print("----------------------------------")

    model.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.2,
        callbacks=[early_stopping],
        verbose=1,
        shuffle=False
    )

    # --------------------------------------------------
    # TEST MODEL
    # --------------------------------------------------

    predictions = model.predict(
        X_test,
        verbose=0
    )

    actual_counts = target_scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).flatten()

    predicted_counts = target_scaler.inverse_transform(
        predictions
    ).flatten()

    mae = np.mean(
        np.abs(actual_counts - predicted_counts)
    )

    print(f"\n{road_name} MAE: {mae:.2f}")

    # --------------------------------------------------
    # PREDICT NEXT FRAME
    # --------------------------------------------------

    latest_sequence = scaled_features[
        -SEQUENCE_LENGTH:
    ]

    latest_sequence = np.expand_dims(
        latest_sequence,
        axis=0
    )

    next_prediction = model.predict(
        latest_sequence,
        verbose=0
    )

    predicted_count = float(
        target_scaler.inverse_transform(
            next_prediction
        )[0][0]
    )

    predicted_count = max(
        0,
        round(predicted_count)
    )

    predicted_density = get_density(
        predicted_count
    )

    print(
        f"{road_name} predicted vehicles: "
        f"{predicted_count}"
    )

    print(
        f"{road_name} predicted density: "
        f"{predicted_density}"
    )

    # --------------------------------------------------
    # SAVE MODEL AND SCALERS
    # --------------------------------------------------

    model.save(
        OUTPUT_DIR / f"{road_name}_lstm.keras"
    )

    joblib.dump(
        feature_scaler,
        OUTPUT_DIR / f"{road_name}_feature_scaler.pkl"
    )

    joblib.dump(
        target_scaler,
        OUTPUT_DIR / f"{road_name}_target_scaler.pkl"
    )

    return {
        "Road": road_name,
        "Actual_Last_Count": int(raw_targets[-1]),
        "Predicted_Next_Count": predicted_count,
        "Predicted_Density": predicted_density,
        "MAE": round(float(mae), 3)
    }


# --------------------------------------------------
# 6. MAIN PROGRAM
# --------------------------------------------------

def main():

    print("\n====================================")
    print(" LSTM TRAFFIC CONGESTION PREDICTION")
    print("====================================")

    data = load_dataset()

    results = []

    for road in ROAD_NAMES:

        result = train_road_model(
            data,
            road
        )

        if result is not None:
            results.append(result)

    if not results:
        print("\nNo models were successfully trained.")
        return

    results_df = pd.DataFrame(results)

    output_file = (
        OUTPUT_DIR
        / "predicted_traffic_results.csv"
    )

    results_df.to_csv(
        output_file,
        index=False
    )

    print("\n====================================")
    print(" PREDICTION COMPLETED")
    print("====================================")

    print(results_df.to_string(index=False))

    print("\nResults saved to:")
    print(output_file)

    print("\nTrained models saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
