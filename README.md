# Predictive Maintenance for Renewable Energy

This project simulates how we can detect faults in Solar Inverters and Wind Turbines BEFORE they fail, using sensor data.

## What it does
It generates real-time sensor data (Voltage, Current, Temperature, Vibration) every minute and flags anomalies.

## Files
- `main_demo.py` - Solar Inverter Simulation
    - Detects: Shaded Panel, Dirty Inverter, Overheating Bearing
- `wind_turbine.py` - Wind Turbine Simulation
    - Detects: Gearbox Wear, Overheating Bearing
    - battery.py - Battery Storage Simulation
    - Detects: Battery Degradation

## Faults Detected
1. **Shaded Panel:** Voltage drops from ~230V to 180V, Current drops
2. **Dirty Inverter:** Temperature rises, Efficiency drops
3. **Gearbox Wear:** Vibration rises above 4.0 mm/s
4. **Overheating Bearing:** Temperature rises above 70°C, Current drops

## How to Run
```bash
pip install matplotlib
python main_demo.py
python wind_turbine.py
