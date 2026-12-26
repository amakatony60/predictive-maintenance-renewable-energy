import matplotlib.pyplot as plt
import pandas as pd

data = {
    "Sensor": [
        "Hydraulic oil",
        "Transformer L1",
        "Transformer L2",
        "Transformer L3",
        "Generator bearing 2",
        "Generator bearing 1",
        "Gearbox oil"
    ],
    "Asset 0": [
        7.70, 7.46, 9.42, 10.60,
        11.21, 8.51, 0.98
    ],
    "Asset 10": [
        2.93, 3.33, 1.26, 0.18,
        -1.18, -3.16, -1.80
    ]
}

df = pd.DataFrame(data)

ax = df.plot(
    x="Sensor",
    y=["Asset 0", "Asset 10"],
    kind="bar",
    figsize=(12, 6)
)

ax.set_title(
    "Sensor Changes During Hydraulic Anomaly Events"
)
ax.set_ylabel("Temperature Change (°C)")
ax.set_xlabel("Sensor")
ax.axhline(y=0, linewidth=0.8)
ax.tick_params(axis="x", rotation=35)

plt.tight_layout()

plt.savefig(
    "visualizations/hydraulic_sensor_changes.png",
    dpi=300
)

plt.show()