import matplotlib.pyplot as plt
import random

# Wind Turbine - Gearbox & Bearing Simulation
minutes = list(range(1, 61))
temps = []
vibrations = []
currents = []

for m in minutes:
    # Normal
    t = random.uniform(45, 58)
    vib = random.uniform(1.0, 2.5)
    c = random.uniform(8.0, 10.0)
    fault = "Normal"

    # Fault 1: Gearbox Wear (Minute 20-30) - Vibration dey rise small
    if 20 <= m <= 30:
        vib = random.uniform(4.0, 5.5)
        t = random.uniform(60, 68)
        fault = "ALERT: Gearbox Wear - Vibration High"

    # Fault 2: Overheating Bearing (Minute 40-60) - Temp shoot up
    if 40 <= m <= 60:
        t = random.uniform(78, 92)
        vib = random.uniform(6.0, 8.0)
        c = random.uniform(5.0, 6.5)
        fault = "ALERT: Overheating Bearing - STOP TURBINE!"

    temps.append(t)
    vibrations.append(vib)
    currents.append(c)
    print(f"Minute {m}: Temp={t:.1f}C, Vibration={vib:.2f} mm/s, Current={c:.2f}A -> {fault}")

# Graph
plt.figure(figsize=(10, 6))

plt.subplot(3, 1, 1)
plt.plot(minutes, temps, color='red')
plt.axhline(y=70, color='black', linestyle='--', label='Danger 70C')
plt.ylabel('Temp (C)')
plt.title('Predictive Maintenance - Wind Turbine')
plt.legend()
plt.grid(True)

plt.subplot(3, 1, 2)
plt.plot(minutes, vibrations, color='purple')
plt.axhline(y=4.0, color='black', linestyle='--', label='Danger 4.0 mm/s')
plt.ylabel('Vibration')
plt.legend()
plt.grid(True)

plt.subplot(3, 1, 3)
plt.plot(minutes, currents, color='blue')
plt.xlabel('Minute')
plt.ylabel('Current (A)')
plt.grid(True)

plt.tight_layout()
plt.show()
