import pandas as pd

def load_data():
    # Load doctor lookup
    doctor_lookup = pd.read_excel("data/Doctor_lookup.xlsx")
    doctor_lookup = doctor_lookup.loc[:, ~doctor_lookup.columns.str.contains("^Unnamed")]
    doctor_lookup = doctor_lookup.dropna(how="all")
    doctor_lookup.rename(columns={"Doctor Name": "Doctor"}, inplace=True)
    doctor_lookup["Doctor"] = doctor_lookup["Doctor"].astype(str).str.strip()

    # Load EMR
    medical_record = pd.read_excel("data/EMR.xlsx")
    medical_record = medical_record.dropna(how="all")
    medical_record.rename(columns={"DOB": "Date_of_Birth"}, inplace=True)

    # Load patient CSV
    patient_data = pd.read_csv("data/patient.csv")
    patient_data.rename(columns={"DOB": "Date_of_Birth"}, inplace=True)

    return doctor_lookup, medical_record, patient_data

