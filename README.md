AIoT-Based Smart Traffic Management System for Bengaluru

An AIoT-powered smart traffic management system designed to monitor real-time traffic, detect and track vehicles, predict congestion, and dynamically optimize traffic signals using YOLOv8, LSTM models, MQTT (Mosquitto), and a Streamlit dashboard.

🎥 Project Demo
Watch the working demonstration of the project here:  
[Project Demo Video (Google Drive)](https://drive.google.com/file/d/1rhUO9iSeNdziUpk9xMY5H7E5e-eWiIrI/view?usp=drivesdk)

Key Features
- Vehicle Detection & Tracking: Uses YOLOv8 (`yolov8n.pt`, `yolov8s.pt`) and custom tracking scripts for real-time vehicle detection and trajectory analysis.
- Congestion Prediction: Evaluates and compares LSTM models to forecast traffic congestion.
- Dynamic Signal Optimization: Automatically adjusts traffic signal timings based on live traffic density and four-way analysis.
- IoT & MQTT Integration: Simulates virtual sensors and communicates live signal states via an MQTT broker (Eclipse Mosquitto).
- Interactive Dashboard: Real-time monitoring and visualization built with Streamlit.

📁 Repository Structure
- dataset/drone_frames/ – Drone frame datasets for traffic analysis
- iot_simulation/ – Virtual IoT sensor publisher scripts
- output/`l & videos/ – Processed outputs and video samples
- live_traffic_controller.py – Main real-time traffic controller
- traffic_signal_simulator.py – Traffic signal state simulator
- traffic_dashboard.py – Streamlit web dashboard
- vehicle_detection.py / vehicle_tracking.py / tracking.py – Detection and tracking modules
- dataset_congestion_prediction.py / evaluate_lstm_models.py – LSTM congestion prediction scripts
- dynamic_signal_optimization.py – Signal timing optimization logic
- mqtt_signal_publisher.py / mqtt_signal_subscriber.py / traffic_mqtt.py – MQTT communication scripts

⚙️ Prerequisit
- Python 3.x
- [Eclipse Mosquitto MQTT Broker](https://mosquitto.org/) installed on Windows (default path: C:\Program Files\mosquitto\)
- Required Python libraries (e.g., `ultralytics`, `streamlit`, `paho-mqtt`, etc.)

🚀 How to Run (Windows PowerShell)

1. Check that the Mosquitto MQTT service is running:
   powershell
   Get-Service mosquitto
   

2. Start the virtual IoT sensor publisher:
   powershell
   python .\iot_simulation\mqtt_virtual_sensor_publisher.py
   

3. Run the live traffic controller:
   powershell
   python .\live_traffic_controller.py
   

4. Monitor MQTT traffic signal messages (optional):
   powershell
   & "C:\Program Files\mosquitto\mosquitto_sub.exe" -h localhost -t traffic/signal -v
   

5. Start the traffic signal simulator:
   powershell
   python .\traffic_signal_simulator.py
   

6. Launch the Streamlit traffic dashboard:
   powershell
   python -m streamlit run traffic_dashboard.py
   

> Tip: Run commands 2 through 6 in separate PowerShell windows so all services run simultaneously.

👤 Author
Devadarshini E ([@devadarshu](https://github.com/devadarshu))
