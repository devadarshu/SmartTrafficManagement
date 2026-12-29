
from pathlib import Path
import pandas as pd
import json

BASE_DIR = Path(__file__).resolve().parent
OUTPUT = BASE_DIR / "output"

PASS = 0
WARN = 0
FAIL = 0


def report(status, message):
    global PASS, WARN, FAIL

    if status == "PASS":
        PASS += 1
        symbol = "[PASS]"
    elif status == "WARNING":
        WARN += 1
        symbol = "[WARNING]"
    else:
        FAIL += 1
        symbol = "[FAIL]"

    print(f"{symbol} {message}")


def check_file(relative_path):
    path = BASE_DIR / relative_path
    if path.is_file():
        report("PASS", f"File exists: {relative_path}")
        return path

    report("FAIL", f"Missing file: {relative_path}")
    return None


def read_csv(relative_path):
    path = check_file(relative_path)

    if path is None:
        return None

    try:
        return pd.read_csv(path)
    except Exception as error:
        report("FAIL", f"Cannot read {relative_path}: {error}")
        return None


def check_columns(df, required, name):
    if df is None:
        return False

    missing = [column for column in required if column not in df.columns]

    if missing:
        report("FAIL", f"{name}: missing columns {missing}")
        return False

    report("PASS", f"{name}: required columns present")
    return True


def density(count):
    if count <= 5:
        return "LOW"
    elif count <= 15:
        return "MEDIUM"
    return "HIGH"


def main():
    roads = {"ROAD_1", "ROAD_2", "ROAD_3", "ROAD_4"}

    print("\n" + "=" * 60)
    print("SMART TRAFFIC MANAGEMENT SYSTEM")
    print("FINAL PROJECT VALIDATION")
    print("=" * 60)

    # -------------------------------------------------
    # 1. VEHICLE DETECTION AND FOUR-ROAD ANALYSIS
    # -------------------------------------------------

    print("\n1. FOUR-ROAD TRAFFIC ANALYSIS")

    frame_file = "output/four_way_analysis/four_road_frame_analysis.csv"

    frames = read_csv(frame_file)

    frame_columns = [
        "Frame", "Image", "Road", "Vehicle_Count",
        "Density", "Car", "Motorcycle", "Bus", "Truck"
    ]

    if check_columns(frames, frame_columns, "Frame analysis"):
        if set(frames["Road"].dropna().unique()) == roads:
            report("PASS", "All four roads are present")
        else:
            report("FAIL", "Four-road data is incomplete")

        class_total = frames[
            ["Car", "Motorcycle", "Bus", "Truck"]
        ].sum(axis=1)

        if (frames["Vehicle_Count"] == class_total).all():
            report("PASS", "Vehicle counts match class totals")
        else:
            report("FAIL", "Vehicle count and class totals differ")

        expected_density = frames["Vehicle_Count"].apply(density)

        if (frames["Density"] == expected_density).all():
            report("PASS", "Frame density labels match current thresholds")
        else:
            report(
                "WARNING",
                "Some historical frame density labels use different thresholds"
            )

        print("\nRecords per road:")
        print(frames.groupby("Road").size().to_string())

    summary = read_csv(
        "output/four_way_analysis/four_road_traffic_summary.csv"
    )

    if check_columns(
        summary,
        ["Road", "Unique_Vehicles", "Average_Vehicles",
         "Peak_Vehicles", "Traffic_Density"],
        "Traffic summary"
    ):
        if set(summary["Road"].dropna().unique()) == roads:
            report("PASS", "Traffic summary contains four roads")
        else:
            report("FAIL", "Traffic summary road list is incomplete")

    # -------------------------------------------------
    # 2. VEHICLE TRACKING AND TRAJECTORY
    # -------------------------------------------------

    print("\n2. VEHICLE TRACKING AND TRAJECTORY")

    movement = read_csv(
        "output/trajectory/vehicle_movement_summary.csv"
    )

    if check_columns(
        movement,
        ["Vehicle_ID", "Vehicle_Class", "Observations",
         "Start_X", "Start_Y", "End_X", "End_Y",
         "Turn_Angle", "Movement_Direction"],
        "Movement summary"
    ):
        if len(movement) > 0:
            report("PASS", f"Movement records found: {len(movement)}")
        else:
            report("WARNING", "Movement summary is empty")

    trajectory = read_csv(
        "output/trajectory/vehicle_trajectory_points.csv"
    )

    if check_columns(
        trajectory,
        ["Frame", "Vehicle_ID", "Vehicle_Class",
         "Center_X", "Center_Y"],
        "Trajectory points"
    ):
        if len(trajectory) > 0:
            report("PASS", f"Trajectory points found: {len(trajectory)}")
        else:
            report("WARNING", "Trajectory points are empty")

    check_file("output/trajectory/trajectory_output.mp4")

    # -------------------------------------------------
    # 3. LSTM PREDICTION
    # -------------------------------------------------

    print("\n3. LSTM PREDICTION")

    prediction = read_csv(
        "output/congestion_prediction/predicted_traffic_results.csv"
    )

    if check_columns(
        prediction,
        ["Road", "Actual_Last_Count", "Predicted_Next_Count",
         "Predicted_Density", "MAE"],
        "LSTM predictions"
    ):
        if set(prediction["Road"].dropna().unique()) == roads:
            report("PASS", "Predictions available for all four roads")
        else:
            report("FAIL", "Predictions are missing one or more roads")

        expected = prediction["Predicted_Next_Count"].apply(density)

        if (prediction["Predicted_Density"] == expected).all():
            report("PASS", "LSTM prediction density labels are consistent")
        else:
            report("FAIL", "LSTM prediction density labels are inconsistent")

        if (prediction["Predicted_Next_Count"] >= 0).all():
            report("PASS", "Predicted vehicle counts are non-negative")
        else:
            report("FAIL", "Negative vehicle prediction found")

    for road in roads:
        check_file(
            f"output/congestion_prediction/{road}_lstm.keras"
        )
        check_file(
            f"output/congestion_prediction/{road}_feature_scaler.pkl"
        )
        check_file(
            f"output/congestion_prediction/{road}_target_scaler.pkl"
        )

    # -------------------------------------------------
    # 4. LSTM MODEL EVALUATION
    # -------------------------------------------------

    print("\n4. LSTM MODEL EVALUATION")

    metrics = read_csv(
        "output/lstm_evaluation/lstm_evaluation_metrics.csv"
    )

    if check_columns(
        metrics,
        ["Road", "Test_Records", "MAE", "RMSE", "R2"],
        "LSTM evaluation"
    ):
        print("\nLSTM evaluation metrics:")
        print(metrics.to_string(index=False))

    baseline = read_csv(
        "output/lstm_evaluation/lstm_baseline_comparison.csv"
    )

    if check_columns(
        baseline,
        ["Road", "LSTM_MAE", "Previous_Frame_MAE",
         "Training_Mean_MAE", "LSTM_RMSE",
         "Previous_Frame_RMSE", "Training_Mean_RMSE"],
        "Baseline comparison"
    ):
        print("\nBaseline comparison:")
        print(baseline.to_string(index=False))

        report(
            "WARNING",
            "LSTM performance must be judged against the baseline; "
            "do not claim it outperforms all baseline methods"
        )

    # -------------------------------------------------
    # 5. DYNAMIC SIGNAL OPTIMIZATION
    # -------------------------------------------------

    print("\n5. DYNAMIC SIGNAL OPTIMIZATION")

    signal = read_csv(
        "output/signal_optimization/dynamic_signal_timings.csv"
    )

    signal_columns = [
        "Road", "Predicted_Vehicles", "Predicted_Density",
        "Green_Time_Seconds", "Yellow_Time_Seconds",
        "Red_Time_Seconds", "Total_Cycle_Seconds"
    ]

    if check_columns(signal, signal_columns, "Signal timings"):
        if set(signal["Road"].dropna().unique()) == roads and len(signal) == 4:
            report("PASS", "Signal timings contain exactly four roads")
        else:
            report("FAIL", "Signal timing road records are incorrect")

        if signal["Green_Time_Seconds"].sum() == 60:
            report("PASS", "Total green-time budget is 60 seconds")
        else:
            report("FAIL", "Total green-time budget is not 60 seconds")

        if (signal["Yellow_Time_Seconds"] == 5).all():
            report("PASS", "Yellow time is 5 seconds for every road")
        else:
            report("FAIL", "Yellow timing is inconsistent")

        if (signal["Total_Cycle_Seconds"] == 80).all():
            report("PASS", "Every road has an 80-second cycle")
        else:
            report("FAIL", "Signal cycle duration is incorrect")

        expected_red = (
            signal["Total_Cycle_Seconds"]
            - signal["Green_Time_Seconds"]
            - signal["Yellow_Time_Seconds"]
        )

        if (signal["Red_Time_Seconds"] == expected_red).all():
            report("PASS", "Red timings match cycle calculations")
        else:
            report("FAIL", "Red timing calculations are inconsistent")

        if (
            (signal["Green_Time_Seconds"] >= 10)
            & (signal["Green_Time_Seconds"] <= 30)
        ).all():
            report("PASS", "Green timings respect minimum and maximum limits")
        else:
            report("FAIL", "Green timing limits are violated")

        if prediction is not None:
            if check_columns(
                prediction,
                ["Road", "Predicted_Next_Count", "Predicted_Density"],
                "Prediction-to-signal comparison"
            ):
                merged = signal.merge(
                    prediction,
                    on="Road",
                    suffixes=("_signal", "_prediction")
                )

                counts_match = (
                    merged["Predicted_Vehicles"]
                    == merged["Predicted_Next_Count"]
                ).all()

                density_match = (
                    merged["Predicted_Density_signal"]
                    == merged["Predicted_Density_prediction"]
                ).all()

                if counts_match and density_match:
                    report("PASS", "Signal optimizer matches latest LSTM predictions")
                else:
                    report("WARNING", "Signal file may not use the latest predictions")

    check_file("output/signal_optimization/dynamic_signal_timings.json")

    # -------------------------------------------------
    # 6. SCENARIO TESTING
    # -------------------------------------------------

    print("\n6. SCENARIO TESTING")

    scenarios = read_csv(
        "output/scenario_testing/traffic_scenario_results.csv"
    )

    scenario_columns = [
        "Scenario", "Road", "Predicted_Vehicles",
        "Predicted_Density", "Green_Time_Seconds",
        "Yellow_Time_Seconds", "Red_Time_Seconds",
        "Total_Cycle_Seconds"
    ]

    if check_columns(scenarios, scenario_columns, "Scenario testing"):
        for scenario, group in scenarios.groupby("Scenario"):
            if len(group) == 4 and set(group["Road"]) == roads:
                report("PASS", f"{scenario}: all four roads tested")
            else:
                report("FAIL", f"{scenario}: incomplete road records")

            if group["Green_Time_Seconds"].sum() == 60:
                report("PASS", f"{scenario}: green-time budget is correct")
            else:
                report("FAIL", f"{scenario}: green-time budget is incorrect")

            if (group["Total_Cycle_Seconds"] == 80).all():
                report("PASS", f"{scenario}: cycle duration is correct")
            else:
                report("FAIL", f"{scenario}: cycle duration is incorrect")

        report(
            "WARNING",
            "Scenario tests use controlled inputs; they do not prove "
            "real-world traffic prediction accuracy"
        )

    # -------------------------------------------------
    # 7. VIRTUAL IOT AND MQTT FILES
    # -------------------------------------------------

    print("\n7. VIRTUAL IOT AND MQTT MODULES")

    iot_files = [
        "iot_simulation/virtual_road_sensors.py",
        "iot_simulation/mqtt_virtual_sensor_publisher.py",
        "iot_simulation/mqtt_sensor_monitor.py",
        "live_traffic_controller.py",
        "traffic_signal_simulator.py"
    ]

    for file in iot_files:
        check_file(file)

    check_file("output/four_way_analysis/four_road_regions.json")

    # -------------------------------------------------
    # FINAL REPORT
    # -------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 60)

    print(f"PASS    : {PASS}")
    print(f"WARNING : {WARN}")
    print(f"FAIL    : {FAIL}")

    if FAIL == 0:
        print("\nNo critical validation failures detected.")
    else:
        print("\nPlease investigate the failed checks.")

    print("\nNote:")
    print("This is a file and data consistency check.")
    print("It does not prove live MQTT connectivity,")
    print("real-world prediction accuracy, or physical traffic control.")
    print("=" * 60)


if __name__ == "__main__":
    main()
