import pandas as pd

data = pd.read_csv("scada_data/labelled_scada_dataset_v2.csv")

sensors = ["sensor_13_avg", "sensor_14_avg"]

print("EXACT 205°C READINGS")
print("=" * 50)

for sensor in sensors:
    print(f"\n{sensor}")

    extreme = data[data[sensor] == 205]

    print("Total readings:", len(extreme))
    print("\nBy asset:")
    print(extreme["asset_id"].value_counts())

    print("\nBy event label:")
    print(extreme["event_label"].value_counts())

    print("\nBy train/test period:")
    print(extreme["train_test"].value_counts())

    print("\nBy fault type:")
    print(extreme["fault_type"].value_counts())