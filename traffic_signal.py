import time

# ============================================================
# SMART TRAFFIC SIGNAL OPTIMIZATION
# ============================================================

def calculate_signal_timing(vehicle_count):

    # --------------------------------------------------------
    # LOW TRAFFIC
    # --------------------------------------------------------

    if vehicle_count <= 10:

        density = "LOW"

        green_time = 20
        yellow_time = 5
        red_time = 25

    # --------------------------------------------------------
    # MEDIUM TRAFFIC
    # --------------------------------------------------------

    elif vehicle_count <= 25:

        density = "MEDIUM"

        green_time = 35
        yellow_time = 5
        red_time = 40

    # --------------------------------------------------------
    # HIGH TRAFFIC
    # --------------------------------------------------------

    else:

        density = "HIGH"

        green_time = 50
        yellow_time = 5
        red_time = 55

    return density, green_time, yellow_time, red_time


# ============================================================
# TEST THE SYSTEM
# ============================================================

print("============================================")
print(" SMART TRAFFIC SIGNAL OPTIMIZATION SYSTEM")
print("============================================")

while True:

    try:

        vehicle_count = int(
            input("\nEnter number of vehicles: ")
        )

    except ValueError:

        print("Please enter a valid number.")

        continue

    # --------------------------------------------------------
    # Calculate signal timing
    # --------------------------------------------------------

    density, green, yellow, red = calculate_signal_timing(
        vehicle_count
    )

    # --------------------------------------------------------
    # Display result
    # --------------------------------------------------------

    print("\n--------------------------------------------")

    print(f"Vehicle Count : {vehicle_count}")

    print(f"Traffic Level : {density}")

    print(f"Green Time    : {green} seconds")

    print(f"Yellow Time   : {yellow} seconds")

    print(f"Red Time      : {red} seconds")

    print("--------------------------------------------")

    # --------------------------------------------------------
    # Ask whether to continue
    # --------------------------------------------------------

    choice = input(
        "\nTest another value? (y/n): "
    )

    if choice.lower() != "y":

        break


print("\nTraffic signal optimization test completed.")