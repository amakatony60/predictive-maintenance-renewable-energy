# Predictive Maintenance for Renewable Energy Systems Using Machine Learning

## 1. Project Overview

Wind turbines operate under changing environmental and mechanical conditions. Continuous operation can expose critical components such as bearings, gearboxes, generators, hydraulic systems and transformers to faults that may affect reliability, efficiency and maintenance costs.

This project explores the application of machine learning to predictive maintenance in renewable energy systems, using wind turbine Supervisory Control and Data Acquisition (SCADA) data.

The study investigates whether operational sensor measurements can help distinguish normal operating conditions from recorded anomaly periods. It also examines how fault-related sensor patterns vary between different wind turbines.

The project combines synthetic-data experimentation with an exploratory analysis of real wind turbine SCADA data.

## 2. Research Motivation

Conventional maintenance approaches often rely on scheduled servicing or corrective maintenance after a fault has occurred.

Predictive maintenance offers an alternative by analysing operational data to identify unusual patterns that may indicate developing equipment problems.

For renewable energy systems, this is particularly relevant because unexpected turbine downtime can affect energy generation, equipment availability and maintenance planning.

This project investigates how machine learning can support condition monitoring and maintenance decision-making.

## 3. Project Objectives

The main objectives are to:

1. Explore the relationship between wind turbine operating parameters and equipment anomalies.
2. Develop a machine-learning classification model for distinguishing normal and anomalous operating periods.
3. Process and analyse real SCADA data from multiple wind turbines.
4. Investigate the influence of data quality, sensor behaviour and turbine-specific operating conditions on model performance.
5. Evaluate model performance using classification metrics and event-based validation.
6. Identify limitations and possible improvements for future predictive-maintenance research.

## 4. Dataset and Data Sources

### 4.1 Synthetic Dataset

An initial synthetic wind turbine dataset was developed to establish a basic machine-learning workflow.

The dataset included operational parameters such as:

- Wind speed
- Rotor speed
- Power output
- Temperature
- Vibration
- Electrical current

Three operating categories were considered:

- Normal operation
- Bearing fault
- Gearbox fault

A Random Forest classifier was trained to explore the relationship between these parameters and the assigned operating categories.

The synthetic experiment served as an initial demonstration and was kept separate from the real SCADA investigation.

### 4.2 Real Wind Turbine SCADA Dataset

The project subsequently incorporated the Kaggle dataset titled **Wind Turbine and SCADA for Early Fault Detection**.

The analysis focused on four available Wind Farm A files:

- `0.csv`
- `10.csv`
- `13.csv`
- `14.csv`

The combined dataset contained **216,785 observations and 86 original SCADA features**.

The dataset includes operational measurements relating to:

- Wind speed and direction
- Generator and gearbox temperatures
- Hydraulic system temperature
- Transformer temperatures
- Electrical current and voltage
- Active and reactive power
- Rotor and generator speed

The accompanying event information file was used to identify recorded normal and anomaly periods.

## 5. Data Preparation and Processing

Several preprocessing stages were implemented before model development.

### 5.1 Event-Based Labelling

The original event information was examined and matched against SCADA observations using timestamps.

This was necessary because the event identifiers in the event information file did not consistently correspond to the row identifiers in the supplied SCADA files.

The reconstructed labelled dataset contained:

| Category | Observations |
|---|---:|
| Normal | 11,070 |
| Anomaly | 9,516 |
| Unlabelled | 196,199 |
| **Total** | **216,785** |

Only observations with identifiable normal or anomaly event labels were selected for the main classification experiments.

### 5.2 Feature Selection

The initial labelled model dataset contained 81 numerical sensor features.

Metadata columns such as timestamps, asset identifiers, event labels and the `status_type_id` field were excluded from the model inputs to reduce the risk of information leakage.

An additional experiment focused on average sensor measurements and selected energy-related features.

### 5.3 Data Quality Assessment

The dataset was inspected for missing values, infinite values, constant features and unusual sensor readings.

The investigation identified:

- Missing values in two sensor features.
- Two constant sensor features, `sensor_46` and `sensor_49`.
- Unusually high readings in some sensor measurements, including repeated values of 205°C in generator bearing temperature channels.

The constant features were removed, and missing values were handled using median imputation fitted on the training data.

A separate experiment examined the effect of replacing the repeated 205°C readings with missing values.

## 6. Model Development

The Random Forest classification algorithm was selected for the initial experiments.

The model was configured with:

- Number of estimators: 200
- Maximum tree depth: 15
- Minimum samples required to split: 5
- Minimum samples per leaf: 2
- Class weighting: Balanced
- Random state: 42

The model was trained to classify observations into two categories:

- Normal operation (0)
- Anomalous operation (1)

The experiments included an initial SCADA baseline, a cleaned-data experiment and a separate event-based validation experiment.

## 7. Experimental Results

### 7.1 Initial SCADA Baseline

The first SCADA model used 52 selected sensor features.

| Evaluation metric | Result |
|---|---:|
| Accuracy | 55.04% |
| Anomaly precision | 48% |
| Anomaly recall | 78% |
| ROC-AUC | 0.7659 |

The model identified a relatively high proportion of anomalous observations but also produced many false alarms.

### 7.2 Sensor Data Cleaning Experiment

Repeated 205°C readings in two generator bearing temperature channels were investigated and replaced with missing values in a separate experiment.

After retraining:

| Evaluation metric | Original baseline | 205°C-cleaned model |
|---|---:|---:|
| Accuracy | 55.04% | 53.40% |
| ROC-AUC | 0.7659 | 0.7491 |

The cleaning experiment did not improve model performance. This suggests that the unusual readings were not the only factor affecting classification performance.

### 7.3 Event-Based Validation

A separate experiment was developed to evaluate the model on selected recorded events rather than relying only on the original training/prediction partition.

The selected training observations comprised:

- Asset 0: normal operating event.
- Asset 10: generator bearing failure event.

The validation observations comprised:

- Asset 0: normal operating event.
- Asset 0: hydraulic anomaly event.
- Asset 10: hydraulic anomaly event.

The validation dataset contained 4,011 observations.

| Evaluation metric | Result |
|---|---:|
| Accuracy | 76.66% |
| Normal precision | 80% |
| Normal recall | 70% |
| Anomaly precision | 74% |
| Anomaly recall | 83% |
| ROC-AUC | 0.8879 |

The event-based experiment produced better overall results than the initial baseline. However, the two experiments used different feature sets and data partitions, so their results should not be interpreted as a direct performance comparison.

### 7.4 Event-Level Performance

The event-level evaluation revealed considerable differences between the selected validation events.

| Turbine | Event | Observations | Accuracy / Recall |
|---|---|---:|---:|
| Asset 0 | Normal | 1,995 | 70.13% specificity |
| Asset 0 | Hydraulic anomaly | 1,009 | 67.20% anomaly recall |
| Asset 10 | Hydraulic anomaly | 1,007 | 99.11% anomaly recall |

The results suggest that the model's ability to identify anomalies varies across turbines and events.

In particular, the difference between the two hydraulic anomaly events highlights the importance of investigating turbine-specific operating conditions.

## 8. Feature Importance and Engineering Interpretation

The event-based Random Forest model identified several influential sensor features.

The leading features included:

| Feature | Engineering interpretation |
|---|---|
| `sensor_41_avg` | Hydraulic group oil temperature |
| `sensor_40_avg` | HV transformer phase L3 temperature |
| `sensor_39_avg` | HV transformer phase L2 temperature |
| `sensor_14_avg` | Generator bearing 1 temperature |
| `sensor_38_avg` | HV transformer phase L1 temperature |
| `sensor_13_avg` | Generator bearing 2 temperature |
| `sensor_36_avg` | Rotor-side inverter IGBT driver temperature, phase 2 |

Hydraulic oil temperature and transformer temperature measurements were particularly influential in the trained model.

These rankings represent the model's feature importance, not proof that the measurements directly cause a fault.

### 8.1 Comparing Hydraulic Anomaly Events

A further investigation compared normal and anomalous operating periods within Asset 0 and Asset 10.

The analysis revealed different sensor responses.

For Asset 0, all seven examined temperature measurements increased during the hydraulic anomaly period.

For Asset 10, hydraulic oil and transformer temperatures increased, while generator bearing and gearbox oil temperatures decreased.

This suggests that the same recorded anomaly category may be associated with different sensor patterns across turbines.

<details>
<summary>Hydraulic anomaly sensor comparison</summary>

![Sensor Changes During Hydraulic Anomaly Events](predictive_maintenance/visualizations/hydraulic_sensor_changes.png)

The chart compares the change in average sensor temperature between selected normal and hydraulic anomaly periods for the two turbines.

Positive values indicate an increase during the anomaly period, while negative values indicate a decrease.

</details>

## 9. Limitations

The findings should be interpreted in the context of several limitations.

1. **Limited event coverage:** Only a subset of the recorded events matched the available SCADA files.
2. **Limited training diversity:** The event-based model was trained using one selected normal event and one generator bearing anomaly event.
3. **Turbine-specific differences:** The model's performance varied substantially between turbines.
4. **Data quality:** Unusual sensor readings and missing values may affect model behaviour.
5. **Temporal and operational effects:** Differences between normal and anomalous periods may also reflect seasonal conditions, loading and turbine operating characteristics.
6. **Limited generalisation:** The experiments do not establish that the model can reliably detect previously unseen faults across different wind turbines.
7. **Exploratory validation:** The results do not represent deployment-ready predictive-maintenance performance.

The model should therefore be regarded as an exploratory research prototype rather than an operational fault-detection system.

## 10. Future Improvements

Further work could investigate:

- More robust time-series modelling.
- Additional turbine assets and recorded fault events.
- Asset-aware model development and cross-turbine validation.
- Anomaly detection techniques for periods without confirmed fault labels.
- Feature engineering based on electrical and mechanical relationships.
- More detailed investigation of sensor quality and measurement reliability.
- Early-warning approaches that identify abnormal behaviour before recorded failure events.
- Integration with renewable-energy monitoring and maintenance platforms.

## 11. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter / VS Code
- Git and GitHub

## 12. Project Structure

```text
predictive-maintenance-renewable-energy/
│
├── predictive_maintenance/
│   ├── scada_data/
│   ├── model_data/
│   ├── visualizations/
│   ├── generate_dataset.py
│   ├── train_model.py
│   ├── inspect_scada.py
│   ├── rebuild_scada_labels.py
│   ├── prepare_model_data.py
│   ├── clean_model_data.py
│   ├── train_scada_model.py
│   ├── prepare_event_validation.py
│   ├── train_event_validation.py
│   └── evaluate_event_performance.py
│
├── main_demo.py
├── battery.py
├── README.md
└── ...
```

## 13. Conclusion

This project explores the use of machine learning for predictive maintenance in wind energy systems through synthetic-data experimentation and real SCADA data analysis.

The experiments demonstrate that Random Forest models can identify patterns associated with recorded anomalous operating periods. However, the event-level results also reveal substantial differences in model performance across turbines.

An important finding is that fault classification cannot be evaluated through overall accuracy alone. Sensor behaviour, data quality, event selection and turbine-specific operating conditions all influence the results.

The study provides a foundation for further research into intelligent condition monitoring, data-driven maintenance strategies and the application of machine learning to renewable-energy systems.

---

**Project focus:** Electrical Engineering | Renewable Energy | Predictive Maintenance | Machine Learning | SCADA Data Analysis

**Disclaimer:** This is an academic and exploratory research project. The models have not been validated for operational deployment.
