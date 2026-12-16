import matplotlib.pyplot as plt
import random

# Battery Storage Simulation - 24 Hours
hours = list(range(0, 24))
charge = []
health = 100

for h in hours:
    # Daytime: Sun dey charge battery (6am - 6pm)
    if 6 <= h <= 18:
        level = random.uniform(70, 100)
        status = "Charging - Solar"
    else:
        # Night: House dey use battery
        level = random.uniform(30, 65)
        status = "Discharging - Night Use"

    # Battery dey old - health dey drop small small
    if h > 15:
        level = level - 10
        status = "ALERT: Battery Degradation - Health Low"

    charge.append(level)
    print(f"Hour {h}:00 - Battery {level:.1f}% -> {status}")

# Graph
plt.figure(figsize=(10, 4))
plt.plot(hours, charge, marker='o', color='green')
plt.axhline(y=50, color='red', linestyle='--', label='Low Battery 50%')
plt.xlabel('Hour of Day')
plt.ylabel('Battery %')
plt.title('Battery Storage - Charge / Discharge')
plt.legend()
plt.grid(True)
plt.show()