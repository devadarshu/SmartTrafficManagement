
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from datetime import datetime
import json
import time
import paho.mqtt.client as mqtt
from streamlit_autorefresh import st_autorefresh


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Traffic Management System",
    page_icon="🚦",
    layout="wide"
)

st_autorefresh(
    interval=3000,
    key="traffic_dashboard_refresh"
)

BASE_DIR = Path(__file__).resolve().parent

TRAFFIC_FILE = (
    BASE_DIR / "output" / "four_way_analysis"
    / "four_road_frame_analysis.csv"
)

PREDICTION_FILE = (
    BASE_DIR / "output" / "congestion_prediction"
    / "predicted_traffic_results.csv"
)

SIGNAL_FILE = (
    BASE_DIR / "output" / "signal_optimization"
    / "dynamic_signal_timings.csv"
)

ROAD_ORDER = [
    "ROAD_1",
    "ROAD_2",
    "ROAD_3",
    "ROAD_4"
]

SENSOR_TIMEOUT = 12


# ==========================================
# 2. DASHBOARD STYLE
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
h1 {
    color: #16325c;
}
.road-card {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD CSV DATA
# ==========================================

@st.cache_data(ttl=5)
def load_csv(path):

    try:
        if Path(path).exists():
            return pd.read_csv(path)

    except Exception as error:
        print("CSV loading error:", error)

    return pd.DataFrame()


traffic = load_csv(TRAFFIC_FILE)
predictions = load_csv(PREDICTION_FILE)
signals = load_csv(SIGNAL_FILE)


# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

def normalize_key(value):
    return str(value).strip().lower().replace(" ", "_")


def get_value(data, possible_keys, default=0):

    if not isinstance(data, dict):
        return default

    normalized = {
        normalize_key(key): value
        for key, value in data.items()
    }

    for key in possible_keys:

        key = normalize_key(key)

        if key in normalized:
            return normalized[key]

    return default


def safe_int(value, default=0):

    try:
        if pd.isna(value):
            return default

        return int(float(value))

    except (ValueError, TypeError):
        return default


def get_road_name(data):

    road = get_value(
        data,
        ["Road", "road", "road_id"],
        ""
    )

    if not road:
        return None

    road = str(road).upper().replace(" ", "_")

    if road in ROAD_ORDER:
        return road

    return None


# ==========================================
# 5. MQTT LIVE CONNECTION
# ==========================================

@st.cache_resource
def create_mqtt_connection():

    mqtt_data = {
        "connected": False,
        "readings": {},
        "status": {},
        "last_seen": {},
        "signals": {},
        "signal_last_seen": {},
        "error": None
    }

    def on_connect(
        client, userdata, flags, reason_code, properties
    ):

        if reason_code == 0:

            mqtt_data["connected"] = True
            mqtt_data["error"] = None

            client.subscribe("traffic/+/sensor", qos=1)
            client.subscribe("traffic/+/status", qos=1)
            client.subscribe("traffic/signal", qos=1)

            print("Dashboard connected to MQTT broker.")

        else:

            mqtt_data["connected"] = False
            mqtt_data["error"] = str(reason_code)

    def on_disconnect(
        client, userdata, disconnect_flags,
        reason_code, properties
    ):

        mqtt_data["connected"] = False

    def save_signal_message(payload):

        # Support a single road dictionary or a list of roads.

        if isinstance(payload, list):

            signal_items = payload

        elif isinstance(payload, dict):

            # Support a dictionary containing a list of road records.

            records = get_value(
                payload,
                ["signals", "roads", "data"],
                None
            )

            if isinstance(records, list):
                signal_items = records
            else:
                signal_items = [payload]

        else:
            return

        for item in signal_items:

            if not isinstance(item, dict):
                continue

            road = get_road_name(item)

            if road is None:
                continue

            mqtt_data["signals"][road] = item
            mqtt_data["signal_last_seen"][road] = time.time()

    def on_message(client, userdata, message):

        try:

            payload = json.loads(
                message.payload.decode("utf-8")
            )

            # SIGNAL TIMING MESSAGES

            if message.topic == "traffic/signal":

                save_signal_message(payload)
                return

            topic_parts = message.topic.split("/")

            if len(topic_parts) != 3:
                return

            road_number = (
                topic_parts[1]
                .replace("road", "")
            )

            road = f"ROAD_{road_number}"

            if road not in ROAD_ORDER:
                return

            # SENSOR READINGS

            if topic_parts[2] == "sensor":

                if not isinstance(payload, dict):
                    return

                mqtt_data["readings"][road] = payload
                mqtt_data["last_seen"][road] = time.time()
                mqtt_data["status"][road] = "ONLINE"

            # SENSOR STATUS

            elif topic_parts[2] == "status":

                if isinstance(payload, dict):

                    status = str(
                        payload.get(
                            "status",
                            "UNKNOWN"
                        )
                    ).upper()

                    mqtt_data["status"][road] = status

        except Exception as error:

            print("MQTT message error:", error)

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id="STREAMLIT_TRAFFIC_DASHBOARD"
    )

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message

    try:

        client.connect("localhost", 1883, 60)
        client.loop_start()

    except Exception as error:

        mqtt_data["error"] = str(error)

    return client, mqtt_data


mqtt_client, mqtt_data = create_mqtt_connection()


# ==========================================
# 6. PREPARE CURRENT TRAFFIC DATA
# ==========================================

def get_fallback_traffic():

    if traffic.empty:
        return {}

    required = ["Frame", "Road"]

    if not all(column in traffic.columns for column in required):
        return {}

    latest_frame = traffic["Frame"].max()

    latest = traffic[
        traffic["Frame"] == latest_frame
    ]

    result = {}

    for _, row in latest.iterrows():

        result[row["Road"]] = {
            "Vehicle_Count": row.get("Vehicle_Count", 0),
            "Car": row.get("Car", 0),
            "Motorcycle": row.get("Motorcycle", 0),
            "Bus": row.get("Bus", 0),
            "Truck": row.get("Truck", 0),
            "Density": row.get("Density", "UNKNOWN")
        }

    return result


fallback_data = get_fallback_traffic()

traffic_rows = []
current_time = time.time()

for road in ROAD_ORDER:

    reading = mqtt_data["readings"].get(road, {})

    last_seen = mqtt_data["last_seen"].get(road)

    sensor_status = mqtt_data["status"].get(
        road, "UNKNOWN"
    )

    is_live = (
        bool(reading)
        and last_seen is not None
        and current_time - last_seen <= SENSOR_TIMEOUT
        and sensor_status != "OFFLINE"
    )

    if is_live:

        traffic_rows.append({
            "Road": road,
            "Vehicle_Count": safe_int(
                get_value(reading, ["vehicle_count"])
            ),
            "Car": safe_int(
                get_value(reading, ["car_count"])
            ),
            "Motorcycle": safe_int(
                get_value(reading, ["motorcycle_count"])
            ),
            "Bus": safe_int(
                get_value(reading, ["bus_count"])
            ),
            "Truck": safe_int(
                get_value(reading, ["truck_count"])
            ),
            "Density": str(
                get_value(
                    reading,
                    ["traffic_density"],
                    "UNKNOWN"
                )
            ).upper(),
            "Source": "MQTT LIVE"
        })

    else:

        fallback = fallback_data.get(road, {})

        traffic_rows.append({
            "Road": road,
            "Vehicle_Count": safe_int(
                fallback.get("Vehicle_Count", 0)
            ),
            "Car": safe_int(fallback.get("Car", 0)),
            "Motorcycle": safe_int(
                fallback.get("Motorcycle", 0)
            ),
            "Bus": safe_int(fallback.get("Bus", 0)),
            "Truck": safe_int(fallback.get("Truck", 0)),
            "Density": str(
                fallback.get("Density", "UNKNOWN")
            ).upper(),
            "Source": "CSV FALLBACK"
        })


current_traffic = pd.DataFrame(traffic_rows)

live_count = sum(
    row["Source"] == "MQTT LIVE"
    for row in traffic_rows
)


# ==========================================
# 7. DASHBOARD HEADER
# ==========================================

st.title("🚦 Smart Traffic Management System")

st.write(
    "AI and IoT-based vehicle monitoring, "
    "traffic prediction and dynamic signal optimization."
)

st.caption(
    "Software-based four-way traffic intersection simulation"
)

if mqtt_data["connected"]:
    st.success("MQTT Broker Connected")
else:
    st.error("MQTT Broker Disconnected")

st.caption(
    f"Last dashboard refresh: "
    f"{datetime.now().strftime('%H:%M:%S')}"
)

st.caption(f"Live MQTT sensors: {live_count}/4")

st.divider()


# ==========================================
# 8. LIVE TRAFFIC MONITORING
# ==========================================

st.header("1. Live Traffic Monitoring")

total_vehicles = int(
    current_traffic["Vehicle_Count"].sum()
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Vehicles", total_vehicles)
col2.metric("Roads Monitored", 4)
col3.metric("Live MQTT Sensors", f"{live_count}/4")
col4.metric(
    "Last Updated",
    datetime.now().strftime("%H:%M:%S")
)

st.caption(
    "MQTT readings are used when available. "
    "Historical CSV values are used as fallback."
)


# ==========================================
# 9. ROAD-WISE VEHICLE COUNTS
# ==========================================

st.subheader("Vehicle Count by Road")

count_chart = px.bar(
    current_traffic,
    x="Road",
    y="Vehicle_Count",
    color="Road",
    text="Vehicle_Count",
    title="Current Vehicle Count Across Four Roads"
)

count_chart.update_layout(
    showlegend=False,
    xaxis_title="Road",
    yaxis_title="Number of Vehicles"
)

st.plotly_chart(
    count_chart,
    use_container_width=True
)


# ==========================================
# 10. VEHICLE CLASSIFICATION
# ==========================================

st.subheader("Vehicle Classification")

classification = current_traffic[
    ["Car", "Motorcycle", "Bus", "Truck"]
].sum().reset_index()

classification.columns = [
    "Vehicle Type",
    "Count"
]

if classification["Count"].sum() > 0:

    vehicle_chart = px.pie(
        classification,
        names="Vehicle Type",
        values="Count",
        title="Vehicle Type Distribution",
        hole=0.4
    )

    st.plotly_chart(
        vehicle_chart,
        use_container_width=True
    )

else:

    st.info("No vehicle classification data available.")


# ==========================================
# 11. TRAFFIC DENSITY MONITORING
# ==========================================

st.divider()

st.header("2. Traffic Density Monitoring")

density_colors = {
    "LOW": "🟢",
    "MEDIUM": "🟡",
    "HIGH": "🔴"
}

columns = st.columns(4)

for index, road in enumerate(ROAD_ORDER):

    row = current_traffic[
        current_traffic["Road"] == road
    ]

    with columns[index]:

        if not row.empty:

            count = safe_int(
                row.iloc[0]["Vehicle_Count"]
            )

            density = str(
                row.iloc[0]["Density"]
            )

            source = row.iloc[0]["Source"]

            symbol = density_colors.get(
                density, "⚪"
            )

            st.markdown(
                f"""
                <div class="road-card">
                    <h3>{road}</h3>
                    <h2>{symbol} {density}</h2>
                    <p>Vehicles: <b>{count}</b></p>
                    <p>Source: <b>{source}</b></p>
                </div>
                """,
                unsafe_allow_html=True
            )


# ==========================================
# 12. AI CONGESTION PREDICTION
# ==========================================

st.divider()

st.header("3. AI Traffic Congestion Prediction")

if not predictions.empty:

    required_prediction_columns = [
        "Road",
        "Predicted_Next_Count",
        "Predicted_Density",
        "MAE"
    ]

    if all(
        column in predictions.columns
        for column in required_prediction_columns
    ):

        prediction_order = predictions.set_index("Road")

        for road in ROAD_ORDER:

            if road not in prediction_order.index:
                continue

            row = prediction_order.loc[road]

            st.write(
                f"**{road}** — "
                f"Predicted vehicles: "
                f"{safe_int(row['Predicted_Next_Count'])} | "
                f"Predicted density: "
                f"{row['Predicted_Density']} | "
                f"MAE: {row['MAE']}"
            )

        prediction_chart = px.bar(
            predictions,
            x="Road",
            y="Predicted_Next_Count",
            color="Predicted_Density",
            text="Predicted_Next_Count",
            title="LSTM Predicted Vehicle Counts"
        )

        st.plotly_chart(
            prediction_chart,
            use_container_width=True
        )

        st.caption(
            "Predictions are loaded from saved LSTM model "
            "results. They are not recalculated on every "
            "MQTT dashboard refresh."
        )

    else:

        st.warning(
            "Prediction CSV is missing required columns."
        )

else:

    st.warning(
        "LSTM prediction CSV file is not available."
    )


# ==========================================
# 13. DYNAMIC SIGNAL OPTIMIZATION
# ==========================================

st.divider()

st.header("4. Dynamic Traffic Signal Timings")


# Start with saved CSV signal timings.

signal_display = pd.DataFrame()

required_signal_columns = [
    "Road",
    "Predicted_Vehicles",
    "Predicted_Density",
    "Green_Time_Seconds",
    "Yellow_Time_Seconds",
    "Red_Time_Seconds",
    "Total_Cycle_Seconds"
]

if (
    not signals.empty
    and all(
        column in signals.columns
        for column in required_signal_columns
    )
):

    signal_display = signals[
        required_signal_columns
    ].copy()

    signal_display["Source"] = "CSV"

else:

    st.warning(
        "Signal CSV is unavailable or missing required columns."
    )


# Overlay the latest MQTT signal message for each road.

mqtt_signal_rows = []

for road in ROAD_ORDER:

    payload = mqtt_data["signals"].get(road)

    if not isinstance(payload, dict):
        continue

    mqtt_signal_rows.append({
        "Road": road,
        "Predicted_Vehicles": safe_int(
            get_value(
                payload,
                ["Predicted_Vehicles", "predicted_vehicles"],
                0
            )
        ),
        "Predicted_Density": str(
            get_value(
                payload,
                ["Predicted_Density", "predicted_density"],
                "UNKNOWN"
            )
        ).upper(),
        "Green_Time_Seconds": safe_int(
            get_value(
                payload,
                ["Green_Time_Seconds", "green_time", "green_time_seconds"],
                0
            )
        ),
        "Yellow_Time_Seconds": safe_int(
            get_value(
                payload,
                ["Yellow_Time_Seconds", "yellow_time", "yellow_time_seconds"],
                0
            )
        ),
        "Red_Time_Seconds": safe_int(
            get_value(
                payload,
                ["Red_Time_Seconds", "red_time", "red_time_seconds"],
                0
            )
        ),
        "Total_Cycle_Seconds": safe_int(
            get_value(
                payload,
                ["Total_Cycle_Seconds", "total_cycle", "total_cycle_seconds"],
                0
            )
        ),
        "Source": "MQTT"
    })


if mqtt_signal_rows:

    mqtt_signal_df = pd.DataFrame(mqtt_signal_rows)

    if signal_display.empty:

        signal_display = mqtt_signal_df

    else:

        signal_display = signal_display[
            ~signal_display["Road"].isin(
                mqtt_signal_df["Road"]
            )
        ]

        signal_display = pd.concat(
            [signal_display, mqtt_signal_df],
            ignore_index=True
        )

if not signal_display.empty:

    signal_display = (
        signal_display
        .set_index("Road")
        .reindex(ROAD_ORDER)
        .dropna(how="all")
        .reset_index()
    )

    st.dataframe(
        signal_display,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "MQTT timings are displayed when received. "
        "CSV timings are used when no MQTT timing is available."
    )

    chart_columns = [
        "Green_Time_Seconds",
        "Yellow_Time_Seconds",
        "Red_Time_Seconds"
    ]

    if all(
        column in signal_display.columns
        for column in chart_columns
    ):

        signal_chart_data = signal_display.melt(
            id_vars=["Road"],
            value_vars=chart_columns,
            var_name="Signal",
            value_name="Time (seconds)"
        )

        signal_chart = px.bar(
            signal_chart_data,
            x="Road",
            y="Time (seconds)",
            color="Signal",
            barmode="group",
            title="Green, Yellow and Red Signal Timings"
        )

        st.plotly_chart(
            signal_chart,
            use_container_width=True
        )

    else:

        st.info(
            "Signal timing chart cannot be displayed "
            "because timing columns are missing."
        )

else:

    st.warning("No signal timing data is available.")


# ==========================================
# 14. LIVE IoT SENSOR MONITORING
# ==========================================

st.divider()

st.header("5. Live IoT Sensor Monitoring")

st.subheader("MQTT Broker Connection")

if mqtt_data["connected"]:

    st.success("MQTT Broker Connected")

else:

    st.error("MQTT Broker Disconnected")

    if mqtt_data["error"]:
        st.warning(mqtt_data["error"])

st.write("**Broker:** localhost")
st.write("**Port:** 1883")

st.write(
    "**Sensor Topics:** traffic/road1/sensor "
    "to traffic/road4/sensor"
)

st.write("**Signal Topic:** traffic/signal")

monitor_rows = []

for road in ROAD_ORDER:

    reading = mqtt_data["readings"].get(road, {})

    status = mqtt_data["status"].get(
        road, "UNKNOWN"
    )

    last_seen = mqtt_data["last_seen"].get(road)

    if status == "OFFLINE":

        display_status = "OFFLINE"

    elif last_seen is None:

        display_status = "UNKNOWN"

    elif current_time - last_seen > SENSOR_TIMEOUT:

        display_status = "STALE"

    else:

        display_status = "ONLINE"

    monitor_rows.append({
        "Road": road,
        "Sensor ID": reading.get(
            "sensor_id",
            f"SENSOR_{road[-1]}"
        ),
        "Vehicles": safe_int(
            get_value(reading, ["vehicle_count"])
        ),
        "Cars": safe_int(
            get_value(reading, ["car_count"])
        ),
        "Motorcycles": safe_int(
            get_value(reading, ["motorcycle_count"])
        ),
        "Buses": safe_int(
            get_value(reading, ["bus_count"])
        ),
        "Trucks": safe_int(
            get_value(reading, ["truck_count"])
        ),
        "Density": get_value(
            reading,
            ["traffic_density"],
            "N/A"
        ),
        "Last Seen": (
            datetime.fromtimestamp(last_seen).strftime("%H:%M:%S")
            if last_seen is not None
            else "No message"
        ),
        "Status": display_status
    })


monitor_df = pd.DataFrame(monitor_rows)

st.subheader("Four Virtual Road Sensors")

st.dataframe(
    monitor_df,
    use_container_width=True,
    hide_index=True
)

online = sum(
    row["Status"] == "ONLINE"
    for row in monitor_rows
)

offline = sum(
    row["Status"] == "OFFLINE"
    for row in monitor_rows
)

stale = sum(
    row["Status"] == "STALE"
    for row in monitor_rows
)

unknown = sum(
    row["Status"] == "UNKNOWN"
    for row in monitor_rows
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Online Sensors", online)
col2.metric("Offline Sensors", offline)
col3.metric("Stale Sensors", stale)
col4.metric("Unknown Sensors", unknown)

st.info(
    "This is a software-based IoT simulation. "
    "Virtual sensor readings are replayed from the "
    "existing traffic dataset through MQTT."
)


# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.markdown("""
**Smart Traffic Management System**

AI | YOLOv8 | DeepSORT | LSTM |
Dynamic Signal Optimization | MQTT | Streamlit
""")

st.caption(
    "Final Year Engineering Project – Software Simulation"
)
