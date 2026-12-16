import matplotlib.pyplot as plt
import random

# 1. Simulate 20 minutes of machine data
minutes = list(range(1, 21))
currents = []
temps = []

for m in minutes:
    if m <= 15:
        # Normal
        current = random.uniform(4.0, 5.0)
        temp = random.uniform(40, 55)
    else:
        # Fault dey start - current dey drop, temp dey rise
        current = random.uniform(2.5, 4.0)
        temp = random.uniform(60, 75)
    currents.append(current)
    temps.append(temp)

# 2. Print am like before
for m, c, t in zip(minutes, currents, temps):
    if c < 4.0 and t > 60:
        print(f"Minute {m}: Current={c:.2f}A, Temp={t:.1f}C -> ALERT! Current low, Temp high")
    else:
        print(f"Minute {m}: Current={c:.2f}A, Temp={t:.1f}C -> Normal")

# 3. Draw the graph
plt.figure(figsize=(10, 5))

# Top graph - Current
plt.subplot(2, 1, 1)
plt.plot(minutes, currents, marker='o', color='blue')
plt.axhline(y=4.0, color='red', linestyle='--', label='Danger line (4.0A)')
plt.ylabel('Current (A)')
plt.title('Predictive Maintenance - Machine Health')
plt.legend()
plt.grid(True)

# Bottom graph - Temperature
plt.subplot(2, 1, 2)
plt.plot(minutes, temps, marker='o', color='orange')
plt.axhline(y=60, color='red', linestyle='--', label='Danger line (60C)')
plt.xlabel('Minute')
plt.ylabel('Temperature (C)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
