
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "output"
    / "four_way_analysis"
    / "four_road_frame_analysis.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "output"
    / "lstm_evaluation"
    / "sequence_experiments"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["Car", "Motorcycle", "Bus", "Truck"]

ROADS = ["ROAD_2", "ROAD_3"]

SEQUENCE_LENGTHS = [3, 5, 10, 20]

EPOCHS = 30
BATCH_SIZE = 16


# --------------------------------------------------
# MODEL
# --------------------------------------------------

def build_model(sequence_length):

    model = Sequential([
        Input(shape=(sequence_length, 4)),

        LSTM(64, return_sequences=True),
        Dropout(0.2),

        LSTM(32),
        Dropout(0.2),

        Dense(16, activation="relu"),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )

    return model


# --------------------------------------------------
# EXPERIMENT
# --------------------------------------------------

def run_experiment():

    data = pd.read_csv(INPUT_FILE)

    results = []

    for road in ROADS:

        print("\n" + "=" * 65)
        print("TESTING:", road)
        print("=" * 65)

        road_data = (
            data[data["Road"] == road]
            .sort_values("Frame")
            .reset_index(drop=True)
        )

        feature_data = road_data[FEATURES].values.astype(float)
        target_data = road_data["Vehicle_Count"].values.astype(float)

        split_index = int(len(road_data) * 0.8)

        # Fit scalers using training data only
        feature_scaler = MinMaxScaler()
        target_scaler = MinMaxScaler()

        feature_scaler.fit(feature_data[:split_index])
        target_scaler.fit(target_data[:split_index].reshape(-1, 1))

        scaled_features = feature_scaler.transform(feature_data)
        scaled_targets = target_scaler.transform(
            target_data.reshape(-1, 1)
        ).flatten()

        for sequence_length in SEQUENCE_LENGTHS:

            print(
                f"\nSequence length: {sequence_length}"
            )

            X = []
            y = []
            target_indices = []

            for i in range(
                sequence_length,
                len(road_data)
            ):

                X.append(
                    scaled_features[
                        i - sequence_length:i
                    ]
                )

                y.append(scaled_targets[i])
                target_indices.append(i)

            X = np.array(X)
            y = np.array(y)
            target_indices = np.array(target_indices)

            train_mask = target_indices < split_index
            test_mask = target_indices >= split_index

            X_train = X[train_mask]
            y_train = y[train_mask]

            X_test = X[test_mask]

            actual = target_data[target_indices[test_mask]]

            model = build_model(sequence_length)

            early_stopping = EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True
            )

            model.fit(
                X_train,
                y_train,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                validation_split=0.2,
                callbacks=[early_stopping],
                shuffle=False,
                verbose=0
            )

            scaled_predictions = model.predict(
                X_test,
                verbose=0
            )

            predictions = target_scaler.inverse_transform(
                scaled_predictions
            ).flatten()

            predictions = np.maximum(predictions, 0)

            # Previous-frame baseline
            test_indices = target_indices[test_mask]

            previous_predictions = (
                target_data[test_indices - 1]
            )

            lstm_mae = mean_absolute_error(
                actual, predictions
            )

            previous_mae = mean_absolute_error(
                actual, previous_predictions
            )

            lstm_rmse = np.sqrt(
                mean_squared_error(actual, predictions)
            )

            previous_rmse = np.sqrt(
                mean_squared_error(
                    actual,
                    previous_predictions
                )
            )

            results.append({
                "Road": road,
                "Sequence_Length": sequence_length,
                "LSTM_MAE": round(lstm_mae, 4),
                "Previous_Frame_MAE": round(previous_mae, 4),
                "LSTM_RMSE": round(lstm_rmse, 4),
                "Previous_Frame_RMSE": round(
                    previous_rmse, 4
                ),
                "Test_Records": len(actual)
            })

            print("LSTM MAE:", round(lstm_mae, 4))
            print("Previous-frame MAE:", round(previous_mae, 4))
            print("LSTM RMSE:", round(lstm_rmse, 4))
            print("Previous-frame RMSE:", round(previous_rmse, 4))

    # Save results
    results_df = pd.DataFrame(results)

    output_file = (
        OUTPUT_DIR
        / "sequence_length_comparison.csv"
    )

    results_df.to_csv(output_file, index=False)

    print("\n" + "=" * 65)
    print("SEQUENCE LENGTH COMPARISON")
    print("=" * 65)

    print(results_df.to_string(index=False))

    print("\nResults saved to:")
    print(output_file)


if __name__ == "__main__":
    run_experiment()
