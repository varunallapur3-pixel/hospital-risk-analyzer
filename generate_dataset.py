import pandas as pd
import numpy as np

np.random.seed(42)
n = 2000

age = np.random.randint(18, 90, n)
gender = np.random.choice([0, 1], n)
num_diagnoses = np.random.randint(1, 10, n)
num_medications = np.random.randint(1, 20, n)
num_procedures = np.random.randint(0, 6, n)
time_in_hospital = np.random.randint(1, 15, n)
num_lab_procedures = np.random.randint(1, 80, n)
num_outpatient = np.random.randint(0, 10, n)
num_emergency = np.random.randint(0, 5, n)
num_inpatient = np.random.randint(0, 5, n)
a1c_result = np.random.choice([0, 1, 2, 3], n)
insulin = np.random.choice([0, 1, 2, 3], n)
diabetesMed = np.random.choice([0, 1], n)
discharge_disposition = np.random.choice([1, 2, 3, 6, 11], n)
admission_source = np.random.choice([1, 2, 3, 7], n)

readmitted_prob = (
    0.01 * age +
    0.05 * num_diagnoses +
    0.03 * num_medications +
    0.04 * num_inpatient +
    0.02 * num_emergency +
    0.01 * time_in_hospital -
    0.02 * num_outpatient
)
readmitted_prob = 1 / (1 + np.exp(-readmitted_prob + 3))
readmitted = (np.random.rand(n) < readmitted_prob).astype(int)

df = pd.DataFrame({
    'age': age,
    'gender': gender,
    'num_diagnoses': num_diagnoses,
    'num_medications': num_medications,
    'num_procedures': num_procedures,
    'time_in_hospital': time_in_hospital,
    'num_lab_procedures': num_lab_procedures,
    'num_outpatient_visits': num_outpatient,
    'num_emergency_visits': num_emergency,
    'num_inpatient_visits': num_inpatient,
    'a1c_result': a1c_result,
    'insulin': insulin,
    'diabetes_med': diabetesMed,
    'discharge_disposition': discharge_disposition,
    'admission_source': admission_source,
    'readmitted_30days': readmitted
})

df.to_csv('/home/claude/hospital_readmission.csv', index=False)
print(f"Dataset saved: {df.shape}")
print(df['readmitted_30days'].value_counts())
