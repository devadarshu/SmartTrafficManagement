
import tkinter as tk
from tkinter import ttk
import json
import threading
import queue
import paho.mqtt.client as mqtt
import csv
from pathlib import Path


# =========================================================
# 1. MQTT CONFIGURATION
# =========================================================

BROKER = "localhost"
PORT = 1883

SIGNAL_TOPIC = "traffic/signal"
SENSOR_TOPIC = "traffic/+/sensor"
STATUS_TOPIC = "traffic/+/status"

mqtt_data_queue = queue.Queue()

# =========================================================
# HISTORICAL DATASET CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = (
    BASE_DIR
    / "output"
    / "four_way_analysis"
    / "four_road_frame_analysis.csv"
)

DATASET_DISPLAY_LIMIT = 100


# =========================================================
# 2. ROAD CONFIGURATION
# =========================================================

ROAD_NAMES = [
    "ROAD_1",
    "ROAD_2",
    "ROAD_3",
    "ROAD_4"
]

road_data = {}

for road in ROAD_NAMES:

    road_data[road] = {

        "predicted_vehicles": 0,
        "density": "WAITING",

        "green": 10,
        "yellow": 5,
        "red": 65,

        "received": False,

        "car_count": 0,
        "motorcycle_count": 0,
        "bus_count": 0,
        "truck_count": 0,
        "vehicle_count": 0,

        "sensor_id": "WAITING",
        "sensor_status": "WAITING",
        "timestamp": "--"

    }


# =========================================================
# 3. SIGNAL STATE
# =========================================================

current_road_index = 0
current_signal = "RED"
remaining_time = 0

signals_started = False


# =========================================================
# 4. MQTT CALLBACKS
# =========================================================

def on_connect(client, userdata, flags, reason_code, properties):

    if reason_code == 0:

        print("\nConnected to MQTT Broker!")

        client.subscribe([
            (SIGNAL_TOPIC, 1),
            (SENSOR_TOPIC, 1),
            (STATUS_TOPIC, 1)
        ])

        print("Subscribed to:", SIGNAL_TOPIC)
        print("Subscribed to:", SENSOR_TOPIC)
        print("Subscribed to:", STATUS_TOPIC)

    else:

        print("MQTT connection failed:", reason_code)


def on_message(client, userdata, msg):

    try:

        payload = msg.payload.decode("utf-8")

        # Signal timing messages

        if msg.topic == SIGNAL_TOPIC:

            data = json.loads(payload)

            mqtt_data_queue.put(
                ("signal", data)
            )

        # Live sensor messages

        elif msg.topic.endswith("/sensor"):

            data = json.loads(payload)

            mqtt_data_queue.put(
                ("sensor", data)
            )

        # Sensor online/offline status

        elif msg.topic.endswith("/status"):

            mqtt_data_queue.put(
                ("status", msg.topic, payload)
            )

    except Exception as error:

        print("MQTT message error:", error)


# =========================================================
# 5. MQTT CONNECTION THREAD
# =========================================================

def start_mqtt():

    try:

        client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id="combined_traffic_monitor"
        )

        client.on_connect = on_connect
        client.on_message = on_message

        client.connect(
            BROKER,
            PORT,
            keepalive=60
        )

        client.loop_forever()

    except Exception as error:

        print("MQTT CONNECTION ERROR:", error)


# =========================================================
# 6. MAIN WINDOW
# =========================================================

root = tk.Tk()

root.title(
    "IoT-Based Predictive Smart Traffic Management System"
)

root.geometry("1300x900")

root.minsize(1100, 760)

root.configure(bg="#20252b")


# =========================================================
# 7. TITLE
# =========================================================

title_label = tk.Label(
    root,
    text="SMART TRAFFIC MANAGEMENT SYSTEM",
    font=("Arial", 22, "bold"),
    bg="#20252b",
    fg="white"
)

title_label.pack(pady=(10, 2))


subtitle_label = tk.Label(
    root,
    text="LIVE TRAFFIC DATA AND FOUR-ROAD DYNAMIC SIGNAL OPTIMIZATION",
    font=("Arial", 12, "bold"),
    bg="#20252b",
    fg="#00d9ff"
)

subtitle_label.pack(pady=3)


active_label = tk.Label(
    root,
    text="Waiting for optimized signal data...",
    font=("Arial", 17, "bold"),
    bg="#20252b",
    fg="yellow"
)

active_label.pack(pady=4)


timer_label = tk.Label(
    root,
    text="TIME REMAINING: -- sec",
    font=("Arial", 17, "bold"),
    bg="#20252b",
    fg="cyan"
)

timer_label.pack(pady=2)


connection_label = tk.Label(
    root,
    text="MQTT: WAITING FOR DATA",
    font=("Arial", 11, "bold"),
    bg="#20252b",
    fg="orange"
)

connection_label.pack(pady=3)


# =========================================================
# 8. MAIN CONTENT AREA
# =========================================================

main_frame = tk.Frame(
    root,
    bg="#20252b"
)

main_frame.pack(
    fill="both",
    expand=True,
    padx=10,
    pady=10
)


# =========================================================
# 9. LEFT SIDE - FOUR TRAFFIC SIGNALS
# =========================================================

roads_frame = tk.Frame(
    main_frame,
    bg="#20252b"
)

roads_frame.pack(
    side="left",
    fill="both",
    expand=True,
    padx=(0, 8)
)


signal_heading = tk.Label(
    roads_frame,
    text="FOUR-ROAD TRAFFIC SIGNALS",
    font=("Arial", 14, "bold"),
    bg="#20252b",
    fg="#00d9ff"
)

signal_heading.pack(pady=5)
# Separate frame for the four traffic signal panels

road_grid_frame = tk.Frame(
    roads_frame,
    bg="#20252b"
)

road_grid_frame.pack(
    fill="both",
    expand=True
)


road_widgets = {}


def create_road_panel(parent, road, row, column):

    panel = tk.Frame(
        parent,
        bg="#303943",
        bd=2,
        relief="ridge",
        padx=5,
        pady=5
    )

    panel.grid(
        row=row,
        column=column,
        padx=5,
        pady=5,
        sticky="nsew"
    )

    title = tk.Label(
        panel,
        text=road,
        font=("Arial", 15, "bold"),
        bg="#303943",
        fg="white"
    )

    title.pack(pady=2)

    canvas = tk.Canvas(
        panel,
        width=75,
        height=105,
        bg="black",
        highlightthickness=0
    )

    canvas.pack(pady=4)

    red = canvas.create_oval(
        22, 2, 53, 33,
        fill="#555555",
        outline="white"
    )

    yellow = canvas.create_oval(
        22, 37, 53, 68,
        fill="#555555",
        outline="white"
    )

    green = canvas.create_oval(
        22, 72, 53, 103,
        fill="#555555",
        outline="white"
    )

    status = tk.Label(
        panel,
        text="RED",
        font=("Arial", 13, "bold"),
        bg="#303943",
        fg="red"
    )

    status.pack(pady=2)

    vehicles = tk.Label(
        panel,
        text="Predicted Vehicles: 0",
        font=("Arial", 10),
        bg="#303943",
        fg="white"
    )

    vehicles.pack(pady=2)

    density = tk.Label(
        panel,
        text="Density: WAITING",
        font=("Arial", 10, "bold"),
        bg="#303943",
        fg="cyan"
    )

    density.pack(pady=2)

    timings = tk.Label(
        panel,
        text="G: 10s | Y: 5s | R: 65s",
        font=("Arial", 9),
        bg="#303943",
        fg="white"
    )

    timings.pack(pady=2)

    road_widgets[road] = {

        "canvas": canvas,
        "red": red,
        "yellow": yellow,
        "green": green,

        "status": status,
        "vehicles": vehicles,
        "density": density,
        "timings": timings

    }

for index, road in enumerate(ROAD_NAMES):

    create_road_panel(
        road_grid_frame,
        road,
        index // 2,
        index % 2
    )


road_grid_frame.grid_columnconfigure(0, weight=1)
road_grid_frame.grid_columnconfigure(1, weight=1)

road_grid_frame.grid_rowconfigure(0, weight=1)
road_grid_frame.grid_rowconfigure(1, weight=1)



# =========================================================
# 10. RIGHT SIDE - LIVE SENSOR DATA TABLE
# =========================================================

sensor_frame = tk.Frame(
    main_frame,
    bg="#303943",
    bd=2,
    relief="ridge"
)

sensor_frame.pack(
    side="right",
    fill="both",
    expand=True,
    padx=(8, 0)
)


sensor_heading = tk.Label(
    sensor_frame,
    text="LIVE VIRTUAL SENSOR DATA",
    font=("Arial", 15, "bold"),
    bg="#303943",
    fg="#00d9ff"
)

sensor_heading.pack(pady=12)


sensor_subtitle = tk.Label(
    sensor_frame,
    text="Vehicle classification by road",
    font=("Arial", 10),
    bg="#303943",
    fg="white"
)

sensor_subtitle.pack(pady=3)


# =========================================================
# 11. SENSOR DATA TABLE
# =========================================================

table_container = tk.Frame(
    sensor_frame,
    bg="#303943"
)

table_container.pack(
    fill="x",
    padx=8,
    pady=8
)


columns = (
    "road",
    "cars",
    "bikes",
    "buses",
    "trucks",
    "total",
    "density"
)

sensor_table = ttk.Treeview(
    table_container,
    columns=columns,
    show="headings",
    height=5
)


sensor_table.heading("road", text="ROAD")
sensor_table.heading("cars", text="CARS")
sensor_table.heading("bikes", text="BIKES")
sensor_table.heading("buses", text="BUSES")
sensor_table.heading("trucks", text="TRUCKS")
sensor_table.heading("total", text="TOTAL")
sensor_table.heading("density", text="DENSITY")


sensor_table.column("road", width=80, anchor="center")
sensor_table.column("cars", width=55, anchor="center")
sensor_table.column("bikes", width=55, anchor="center")
sensor_table.column("buses", width=55, anchor="center")
sensor_table.column("trucks", width=55, anchor="center")
sensor_table.column("total", width=60, anchor="center")
sensor_table.column("density", width=85, anchor="center")


style = ttk.Style()

style.theme_use("clam")

style.configure(
    "Treeview",
    background="#20252b",
    foreground="white",
    fieldbackground="#20252b",
    rowheight=32,
    font=("Arial", 9)
)

style.configure(
    "Treeview.Heading",
    background="#00a6c7",
    foreground="white",
    font=("Arial", 9, "bold")
)

style.map(
    "Treeview",
    background=[("selected", "#167ca3")]
)


sensor_table.pack(
    fill="x",
    expand=True
)


for road in ROAD_NAMES:

    sensor_table.insert(
        "",
        "end",
        iid=road,
        values=(
            road,
            0,
            0,
            0,
            0,
            0,
            "WAITING"
        )
    )


# =========================================================
# 12. SENSOR CONNECTION STATUS
# =========================================================

sensor_status_heading = tk.Label(
    sensor_frame,
    text="VIRTUAL SENSOR CONNECTION STATUS",
    font=("Arial", 12, "bold"),
    bg="#303943",
    fg="#00d9ff"
)

sensor_status_heading.pack(pady=(15, 5))


sensor_status_labels = {}


for road in ROAD_NAMES:

    label = tk.Label(
        sensor_frame,
        text=f"{road} | WAITING",
        font=("Arial", 10, "bold"),
        bg="#303943",
        fg="orange",
        anchor="w"
    )

    label.pack(
        fill="x",
        padx=25,
        pady=3
    )

    sensor_status_labels[road] = label


# =========================================================
# 13. LAST SENSOR UPDATE
# =========================================================

last_update_label = tk.Label(
    sensor_frame,
    text="Last sensor update: --",
    font=("Arial", 9),
    bg="#303943",
    fg="white"
)

last_update_label.pack(pady=15)



# =========================================================
# 13A. HISTORICAL TRAFFIC DATASET VIEWER
# =========================================================

dataset_heading = tk.Label(
    sensor_frame,
    text="HISTORICAL TRAFFIC DATASET",
    font=("Arial", 14, "bold"),
    bg="#303943",
    fg="#00d9ff"
)

dataset_heading.pack(pady=(10, 5))


dataset_info_label = tk.Label(
    sensor_frame,
    text="Loading historical dataset...",
    font=("Arial", 9),
    bg="#303943",
    fg="white"
)

dataset_info_label.pack(pady=3)


# Dataset table container

dataset_container = tk.Frame(
    sensor_frame,
    bg="#303943"
)

dataset_container.pack(
    fill="both",
    expand=True,
    padx=8,
    pady=5
)


dataset_columns = (
    "frame",
    "road",
    "cars",
    "motorcycles",
    "buses",
    "trucks",
    "total"
)


dataset_table = ttk.Treeview(
    dataset_container,
    columns=dataset_columns,
    show="headings",
    height=7
)


dataset_table.heading("frame", text="FRAME")
dataset_table.heading("road", text="ROAD")
dataset_table.heading("cars", text="CARS")
dataset_table.heading("motorcycles", text="BIKES")
dataset_table.heading("buses", text="BUSES")
dataset_table.heading("trucks", text="TRUCKS")
dataset_table.heading("total", text="TOTAL")


dataset_table.column("frame", width=65, anchor="center")
dataset_table.column("road", width=80, anchor="center")
dataset_table.column("cars", width=55, anchor="center")
dataset_table.column("motorcycles", width=65, anchor="center")
dataset_table.column("buses", width=55, anchor="center")
dataset_table.column("trucks", width=55, anchor="center")
dataset_table.column("total", width=60, anchor="center")


dataset_scrollbar = ttk.Scrollbar(
    dataset_container,
    orient="vertical",
    command=dataset_table.yview
)

dataset_table.configure(
    yscrollcommand=dataset_scrollbar.set
)


dataset_table.pack(
    side="left",
    fill="both",
    expand=True
)

dataset_scrollbar.pack(
    side="right",
    fill="y"
)


# =========================================================
# LOAD HISTORICAL DATASET
# =========================================================

def refresh_dataset_table():

    try:

        if not DATASET_FILE.exists():

            dataset_info_label.config(
                text="Dataset CSV file not found.",
                fg="orange"
            )

            root.after(5000, refresh_dataset_table)
            return

        with open(
            DATASET_FILE,
            "r",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            reader = csv.DictReader(file)

            records = list(reader)

            fieldnames = reader.fieldnames or []

        required_columns = [
            "Road",
            "Vehicle_Count",
            "Car",
            "Motorcycle",
            "Bus",
            "Truck"
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in fieldnames
        ]

        if missing_columns:

            dataset_info_label.config(
                text=f"Missing dataset columns: {missing_columns}",
                fg="orange"
            )

            root.after(5000, refresh_dataset_table)
            return

        # Find the available frame-number column.

        frame_column = next(
            (
                name for name in [
                    "Frame",
                    "Frame_Number",
                    "frame",
                    "frame_number",
                    "Frame_ID"
                ]
                if name in fieldnames
            ),
            None
        )

        # Display the latest dataset records.

        displayed_records = records[-DATASET_DISPLAY_LIMIT:]

        # Clear old table rows.

        for item in dataset_table.get_children():

            dataset_table.delete(item)

        # Insert updated dataset records.

        for index, record in enumerate(displayed_records):

            frame_number = (
                record.get(frame_column, "")
                if frame_column
                else len(records) - len(displayed_records) + index + 1
            )

            dataset_table.insert(
                "",
                "end",
                values=(
                    frame_number,
                    record["Road"],
                    record["Car"],
                    record["Motorcycle"],
                    record["Bus"],
                    record["Truck"],
                    record["Vehicle_Count"]
                )
            )

        dataset_info_label.config(
            text=(
                f"Total records: {len(records)}"
                f" | Displaying latest: {len(displayed_records)}"
            ),
            fg="#00ff55"
        )

    except Exception as error:

        dataset_info_label.config(
            text=f"Dataset loading error: {error}",
            fg="orange"
        )

        print("DATASET VIEWER ERROR:", error)

    # Refresh the dataset viewer every 5 seconds.

    root.after(
        5000,
        refresh_dataset_table
    )



# =========================================================
# 14. UPDATE TRAFFIC LIGHTS
# =========================================================

def update_road_lights():

    for road in ROAD_NAMES:

        widgets = road_widgets[road]

        canvas = widgets["canvas"]

        canvas.itemconfig(
            widgets["red"],
            fill="#555555"
        )

        canvas.itemconfig(
            widgets["yellow"],
            fill="#555555"
        )

        canvas.itemconfig(
            widgets["green"],
            fill="#555555"
        )

        signal = "RED"

        if signals_started:

            active_road = ROAD_NAMES[
                current_road_index
            ]

            if road == active_road:

                signal = current_signal

        if signal == "RED":

            canvas.itemconfig(
                widgets["red"],
                fill="red"
            )

        elif signal == "YELLOW":

            canvas.itemconfig(
                widgets["yellow"],
                fill="yellow"
            )

        elif signal == "GREEN":

            canvas.itemconfig(
                widgets["green"],
                fill="green"
            )

        widgets["status"].config(
            text=signal,
            fg={
                "RED": "red",
                "YELLOW": "yellow",
                "GREEN": "#00ff55"
            }[signal]
        )


# =========================================================
# 15. UPDATE SIGNAL INFORMATION
# =========================================================

def update_road_information():

    for road in ROAD_NAMES:

        data = road_data[road]

        widgets = road_widgets[road]

        widgets["vehicles"].config(
            text=(
                f"Predicted Vehicles: "
                f"{data['predicted_vehicles']}"
            )
        )

        widgets["density"].config(
            text=f"Density: {data['density']}"
        )

        widgets["timings"].config(
            text=(
                f"G: {data['green']}s | "
                f"Y: {data['yellow']}s | "
                f"R: {data['red']}s"
            )
        )


# =========================================================
# 16. UPDATE LIVE SENSOR TABLE
# =========================================================

def update_sensor_table(road):

    data = road_data[road]

    sensor_table.item(
        road,
        values=(

            road,

            data["car_count"],

            data["motorcycle_count"],

            data["bus_count"],

            data["truck_count"],

            data["vehicle_count"],

            data["density"]

        )
    )

    sensor_status_labels[road].config(
        text=(
            f"{road} | "
            f"{data['sensor_id']} | "
            f"{data['sensor_status']}"
        ),
        fg=(
            "#00ff55"
            if data["sensor_status"] == "ONLINE"
            else "orange"
        )
    )


# =========================================================
# 17. UPDATE MAIN SIGNAL INFORMATION
# =========================================================

def update_main_information():

    if signals_started:

        road = ROAD_NAMES[current_road_index]

        active_label.config(
            text=f"ACTIVE SIGNAL: {road} - {current_signal}",
            fg={
                "RED": "red",
                "YELLOW": "yellow",
                "GREEN": "#00ff55"
            }[current_signal]
        )

        timer_label.config(
            text=f"TIME REMAINING: {remaining_time} sec"
        )


# =========================================================
# 18. PROCESS SENSOR MESSAGES
# =========================================================

def process_sensor_message(data):

    road = data.get("road")

    if road not in ROAD_NAMES:

        print("Unknown sensor road:", road)

        return

    road_data[road]["car_count"] = int(
        data.get("car_count", 0)
    )

    road_data[road]["motorcycle_count"] = int(
        data.get("motorcycle_count", 0)
    )

    road_data[road]["bus_count"] = int(
        data.get("bus_count", 0)
    )

    road_data[road]["truck_count"] = int(
        data.get("truck_count", 0)
    )

    road_data[road]["vehicle_count"] = int(
        data.get("vehicle_count", 0)
    )

    road_data[road]["density"] = str(
        data.get("traffic_density", "UNKNOWN")
    )

    road_data[road]["sensor_id"] = str(
        data.get("sensor_id", "UNKNOWN")
    )

    road_data[road]["sensor_status"] = str(
        data.get("sensor_status", "ONLINE")
    )

    road_data[road]["timestamp"] = str(
        data.get("timestamp", "--")
    )

    update_sensor_table(road)

    last_update_label.config(
        text=(
            "Last sensor update: "
            + road_data[road]["timestamp"]
        )
    )


# =========================================================
# 19. PROCESS SENSOR STATUS MESSAGES
# =========================================================

def process_status_message(topic, payload):

    parts = topic.split("/")

    if len(parts) < 3:
        return

    road_number = parts[1].replace("road", "")

    road = f"ROAD_{road_number}"

    if road not in ROAD_NAMES:
        return

    try:

        status_data = json.loads(payload)

        if isinstance(status_data, dict):

            status = status_data.get(
                "sensor_status",
                status_data.get(
                    "status",
                    status_data.get("state", "UNKNOWN")
                )
            )

        else:

            status = str(status_data)

    except (ValueError, TypeError):

        status = payload.strip()

    road_data[road]["sensor_status"] = str(
        status
    ).upper()

    if not road_data[road]["sensor_id"].startswith("SENSOR"):

        road_data[road]["sensor_id"] = (
            f"SENSOR_{int(road_number):02d}"
        )

    update_sensor_table(road)


# =========================================================
# 20. PROCESS SIGNAL MESSAGES
# =========================================================

def process_signal_message(data):

    global signals_started
    global current_road_index
    global current_signal
    global remaining_time

    road = data.get("Road")

    if road not in ROAD_NAMES:

        print("Unknown signal road:", road)

        return

    try:

        road_data[road]["predicted_vehicles"] = int(
            data["Predicted_Vehicles"]
        )

        road_data[road]["density"] = str(
            data["Predicted_Density"]
        )

        road_data[road]["green"] = int(
            data["Green_Time_Seconds"]
        )

        road_data[road]["yellow"] = int(
            data["Yellow_Time_Seconds"]
        )

        road_data[road]["red"] = int(
            data["Red_Time_Seconds"]
        )

        road_data[road]["received"] = True

        print(f"{road} signal timings updated.")

        if all(
            road_data[name]["received"]
            for name in ROAD_NAMES
        ):

            connection_label.config(
                text="MQTT: SENSOR AND SIGNAL DATA RECEIVED",
                fg="#00ff55"
            )

            if not signals_started:

                signals_started = True

                current_road_index = 0

                current_signal = "GREEN"

                remaining_time = road_data[
                    ROAD_NAMES[current_road_index]
                ]["green"]

                print("\nAll four road timings received.")

                print("Starting dynamic signal cycle...")

        update_road_information()

        update_road_lights()

        update_main_information()

    except (KeyError, ValueError, TypeError) as error:

        print("Invalid signal message:", error)


# =========================================================
# 21. PROCESS MQTT QUEUE
# =========================================================

def process_mqtt_data():

    try:

        while not mqtt_data_queue.empty():

            message = mqtt_data_queue.get_nowait()

            message_type = message[0]

            if message_type == "sensor":

                process_sensor_message(
                    message[1]
                )

            elif message_type == "signal":

                process_signal_message(
                    message[1]
                )

            elif message_type == "status":

                process_status_message(
                    message[1],
                    message[2]
                )

    except Exception as error:

        print("MQTT DATA PROCESSING ERROR:", error)

    root.after(
        200,
        process_mqtt_data
    )


# =========================================================
# 22. SIGNAL CYCLE
# =========================================================

def change_signal():

    global current_signal
    global current_road_index
    global remaining_time

    road = ROAD_NAMES[current_road_index]

    if current_signal == "GREEN":

        current_signal = "YELLOW"

        remaining_time = road_data[
            road
        ]["yellow"]

        print(f"\n{road}: GREEN -> YELLOW")

    elif current_signal == "YELLOW":

        current_road_index = (
            current_road_index + 1
        ) % len(ROAD_NAMES)

        next_road = ROAD_NAMES[
            current_road_index
        ]

        current_signal = "GREEN"

        remaining_time = road_data[
            next_road
        ]["green"]

        print(f"\n{road}: RED")

        print(f"{next_road}: GREEN")

    update_road_lights()

    update_main_information()


# =========================================================
# 23. COUNTDOWN TIMER
# =========================================================

def update_countdown():

    global remaining_time

    if signals_started:

        if remaining_time <= 0:

            change_signal()

        else:

            remaining_time -= 1

        update_main_information()

    root.after(
        1000,
        update_countdown
    )


# =========================================================
# 24. START MQTT THREAD
# =========================================================

mqtt_thread = threading.Thread(
    target=start_mqtt,
    daemon=True
)

mqtt_thread.start()


# =========================================================
# 25. INITIAL DISPLAY
# =========================================================

update_road_information()

update_road_lights()


# =========================================================
# 26. START GUI PROCESSING
# =========================================================

root.after(
    200,
    process_mqtt_data
)

# Load historical dataset

refresh_dataset_table()

root.after(
    1000,
    update_countdown
)


# =========================================================
# 27. RUN APPLICATION
# =========================================================

print("\nStarting combined traffic monitoring window...")

root.mainloop()
