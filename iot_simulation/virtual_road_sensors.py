
import csv
import time
import random
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CSV_FILE = (
    BASE_DIR
    / "output"
    / "four_way_analysis"
    / "four_road_frame_analysis.csv"
)

SENSORS = {
    "ROAD_1": "SENSOR_01",
    "ROAD_2": "SENSOR_02",
    "ROAD_3": "SENSOR_03",
    "ROAD_4": "SENSOR_04"
}


def calculate_density(vehicle_count):
    if vehicle_count <= 5:
        return "LOW"
    elif vehicle_count <= 15:
        return "MEDIUM"
    return "HIGH"


def load_traffic_data():
    if not CSV_FILE.exists():
        raise FileNotFoundError(f"Traffic CSV not found: {CSV_FILE}")

    road_data = {}

    with open(CSV_FILE, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        required = {
            "Road", "Vehicle_Count", "Car",
            "Motorcycle", "Bus", "Truck"
        }

        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError("CSV is missing required columns.")

        for row in reader:
            road = row["Road"].strip()

            if road not in SENSORS:
                continue

            road_data.setdefault(road, []).append({
                "Vehicle_Count": int(float(row["Vehicle_Count"])),
                "Car": int(float(row["Car"])),
                "Motorcycle": int(float(row["Motorcycle"])),
                "Bus": int(float(row["Bus"])),
                "Truck": int(float(row["Truck"]))
            })

    for road in SENSORS:
        if not road_data.get(road):
            raise ValueError(f"No traffic records found for {road}")

    return road_data


def generate_sensor_reading(road, records, index):
    # Select records from different positions to avoid long
    # repeated sequences at the beginning of the dataset.
    record = records[(index * 37) % len(records)]

    vehicle_count = record["Vehicle_Count"]

    return {
        "sensor_id": SENSORS[road],
        "road": road,
        "vehicle_count": vehicle_count,
        "car_count": record["Car"],
        "motorcycle_count": record["Motorcycle"],
        "bus_count": record["Bus"],
        "truck_count": record["Truck"],
        "traffic_density": calculate_density(vehicle_count),
        "sensor_status": "ONLINE",
        "timestamp": datetime.now().isoformat(timespec="seconds")
    }


def display_reading(reading):
    print("\n------------------------------------")
    print("       VIRTUAL IoT SENSOR")
    print("------------------------------------")
    print("Sensor ID       :", reading["sensor_id"])
    print("Road            :", reading["road"])
    print("Vehicle Count   :", reading["vehicle_count"])
    print("Cars            :", reading["car_count"])
    print("Motorcycles     :", reading["motorcycle_count"])
    print("Buses           :", reading["bus_count"])
    print("Trucks          :", reading["truck_count"])
    print("Traffic Density :", reading["traffic_density"])
    print("Sensor Status   :", reading["sensor_status"])
    print("Timestamp       :", reading["timestamp"])


def main():
    print("\nSMART TRAFFIC MANAGEMENT SYSTEM")
    print("FOUR-ROAD VIRTUAL IoT SENSOR NETWORK")

    print("\nLoading existing traffic data...")
    road_data = load_traffic_data()
    print("Traffic data loaded successfully.")

    print("\nFour virtual sensors initialized.")
    for road, sensor_id in SENSORS.items():
        print(f"{sensor_id} --> {road}")

    print("\nStarting sensor simulation...")
    print("Press CTRL + C to stop.")

    index = 0

    try:
        while True:
            for road in SENSORS:
                reading = generate_sensor_reading(
                    road, road_data[road], index
                )
                display_reading(reading)

            index += 1
            time.sleep(3)

    except KeyboardInterrupt:
        print("\nSensor simulation stopped.")
        print("All virtual sensors shut down.")


if __name__ == "__main__":
    main()
