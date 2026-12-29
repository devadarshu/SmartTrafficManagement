
import tkinter as tk
import json
import threading
import queue
import paho.mqtt.client as mqtt


# =========================================================
# MQTT CONFIGURATION
# =========================================================

BROKER = "localhost"
PORT = 1883
TOPIC = "traffic/signal"

mqtt_data_queue = queue.Queue()


# =========================================================
# ROAD CONFIGURATION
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
        "received": False
    }


# =========================================================
# SIGNAL STATE
# =========================================================

current_road_index = 0
current_signal = "RED"
remaining_time = 0

signals_started = False


# =========================================================
# MQTT CALLBACKS
# =========================================================

def on_connect(client, userdata, flags, reason_code, properties):

    if reason_code == 0:
        print("\nConnected to MQTT Broker!")

        client.subscribe(TOPIC, qos=1)

        print("Subscribed to:", TOPIC)

    else:
        print("MQTT connection failed:", reason_code)


def on_message(client, userdata, msg):

    try:
        data = json.loads(msg.payload.decode())

        print("\nMQTT MESSAGE RECEIVED:")
        print(data)

        mqtt_data_queue.put(data)

    except Exception as error:
        print("MQTT message error:", error)


# =========================================================
# MQTT CONNECTION THREAD
# =========================================================

def start_mqtt():

    try:

        client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id="four_road_signal_simulator"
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
# MAIN WINDOW
# =========================================================

root = tk.Tk()

root.title("IoT-Based Predictive Smart Traffic Management System")

root.geometry("1100x900")

root.configure(bg="#20252b")

root.resizable(True, True)


# =========================================================
# TITLE
# =========================================================

title_label = tk.Label(
    root,
    text="SMART TRAFFIC MANAGEMENT SYSTEM",
    font=("Arial", 23, "bold"),
    bg="#20252b",
    fg="white"
)

title_label.pack(pady=(10, 3))


subtitle_label = tk.Label(
    root,
    text="FOUR-ROAD DYNAMIC SIGNAL OPTIMIZATION",
    font=("Arial", 13, "bold"),
    bg="#20252b",
    fg="#00d9ff"
)

subtitle_label.pack(pady=3)


# =========================================================
# ACTIVE SIGNAL INFORMATION
# =========================================================

active_label = tk.Label(
    root,
    text="Waiting for optimized signal data...",
    font=("Arial", 18, "bold"),
    bg="#20252b",
    fg="yellow"
)

active_label.pack(pady=6)


timer_label = tk.Label(
    root,
    text="TIME REMAINING: -- sec",
    font=("Arial", 20, "bold"),
    bg="#20252b",
    fg="cyan"
)

timer_label.pack(pady=3)


connection_label = tk.Label(
    root,
    text="MQTT: WAITING FOR DATA",
    font=("Arial", 12, "bold"),
    bg="#20252b",
    fg="orange"
)

connection_label.pack(pady=3)


# =========================================================
# FOUR ROAD DISPLAY
# =========================================================

roads_frame = tk.Frame(
    root,
    bg="#20252b"
)

roads_frame.pack(
    fill="both",
    expand=True,
    padx=20,
    pady=15
)


road_widgets = {}


def create_road_panel(parent, road, row, column):

    panel = tk.Frame(
        parent,
        bg="#303943",
        bd=2,
        relief="ridge",
        padx=6,
        pady=5
    )

    panel.grid(
        row=row,
        column=column,
        padx=5,
        pady=4,
        sticky="nsew"
    )

    # Road title

    title = tk.Label(
        panel,
        text=road,
        font=("Arial", 18, "bold"),
        bg="#303943",
        fg="white"
    )

    title.pack(pady=2)

    # Traffic light canvas

    canvas = tk.Canvas(
        panel,
        width=100,
        height=130,
        bg="black",
        highlightthickness=0
    )

    canvas.pack(pady=8)

    red = canvas.create_oval(
        33, 2, 67, 36,
        fill="#555555",
        outline="white"
    )

    yellow = canvas.create_oval(
        33, 48, 67, 82,
        fill="#555555",
        outline="white"
    )

    green = canvas.create_oval(
        33, 94, 67, 128,
        fill="#555555",
        outline="white"
    )

    # Road details

    status = tk.Label(
        panel,
        text="RED",
        font=("Arial", 15, "bold"),
        bg="#303943",
        fg="red"
    )

    status.pack(pady=2)

    vehicles = tk.Label(
        panel,
        text="Predicted Vehicles: 0",
        font=("Arial", 11),
        bg="#303943",
        fg="white"
    )

    vehicles.pack(pady=2)

    density = tk.Label(
        panel,
        text="Density: WAITING",
        font=("Arial", 11, "bold"),
        bg="#303943",
        fg="cyan"
    )

    density.pack(pady=2)

    timings = tk.Label(
        panel,
        text="G: 10s | Y: 5s | R: 65s",
        font=("Arial", 10),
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


# Create four road panels

for index, road in enumerate(ROAD_NAMES):

    row = index // 2
    column = index % 2

    create_road_panel(
        roads_frame,
        road,
        row,
        column
    )


roads_frame.grid_columnconfigure(0, weight=1)
roads_frame.grid_columnconfigure(1, weight=1)


# =========================================================
# UPDATE ROAD LIGHTS
# =========================================================

def update_road_lights():

    for road in ROAD_NAMES:

        widgets = road_widgets[road]

        canvas = widgets["canvas"]

        # Turn all lights OFF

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

        # Default all roads to RED

        signal = "RED"

        # Activate the selected road

        if signals_started:

            active_road = ROAD_NAMES[current_road_index]

            if road == active_road:
                signal = current_signal

        # Turn ON the correct light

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
            fg=signal.lower() if signal != "RED" else "red"
        )


# =========================================================
# UPDATE ROAD INFORMATION
# =========================================================

def update_road_information():

    for road in ROAD_NAMES:

        data = road_data[road]

        widgets = road_widgets[road]

        widgets["vehicles"].config(
            text=f"Predicted Vehicles: {data['predicted_vehicles']}"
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
# UPDATE ACTIVE SIGNAL DISPLAY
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
# PROCESS MQTT MESSAGES
# =========================================================

def process_mqtt_data():

    global signals_started
    global current_road_index
    global current_signal
    global remaining_time

    try:

        while not mqtt_data_queue.empty():

            data = mqtt_data_queue.get_nowait()

            # Publisher sends uppercase field names

            road = data.get("Road")

            if road not in ROAD_NAMES:
                print("Unknown road received:", road)
                continue

            # Store predicted traffic and timings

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

            print(f"\n{road} updated successfully!")

            # Check whether all four road messages arrived

            if all(
                road_data[name]["received"]
                for name in ROAD_NAMES
            ):

                connection_label.config(
                    text="MQTT: FOUR-ROAD DATA RECEIVED",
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

    except Exception as error:

        print("MQTT DATA PROCESSING ERROR:", error)

    root.after(
        300,
        process_mqtt_data
    )


# =========================================================
# SIGNAL CYCLE
# =========================================================

def change_signal():

    global current_signal
    global current_road_index
    global remaining_time

    road = ROAD_NAMES[current_road_index]

    if current_signal == "GREEN":

        # GREEN -> YELLOW

        current_signal = "YELLOW"

        remaining_time = road_data[road]["yellow"]

        print(f"\n{road}: GREEN -> YELLOW")

    elif current_signal == "YELLOW":

        # Current road becomes RED.
        # Next road becomes GREEN.

        current_road_index = (
            current_road_index + 1
        ) % len(ROAD_NAMES)

        next_road = ROAD_NAMES[current_road_index]

        current_signal = "GREEN"

        remaining_time = road_data[next_road]["green"]

        print(f"\n{road}: RED")

        print(f"{next_road}: GREEN")

    update_road_lights()

    update_main_information()


# =========================================================
# COUNTDOWN TIMER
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
# START MQTT THREAD
# =========================================================

mqtt_thread = threading.Thread(
    target=start_mqtt,
    daemon=True
)

mqtt_thread.start()


# =========================================================
# INITIAL DISPLAY
# =========================================================

update_road_information()

update_road_lights()


# =========================================================
# START GUI PROCESSING
# =========================================================

root.after(
    300,
    process_mqtt_data
)

root.after(
    1000,
    update_countdown
)


# =========================================================
# RUN APPLICATION
# =========================================================

root.mainloop()
