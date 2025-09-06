

import os
import pandas as pd
from typing_extensions import TypedDict
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langchain_core.prompts import ChatPromptTemplate


groq_api_key = os.getenv("groq_api")

llm = ChatGroq(
    api_key=groq_api_key,
    model_name="llama-3.3-70b-versatile"
)


class State(TypedDict):
    name: str
    date_of_birth: str
    location: str
    preferred_day: str
    preferred_doctor: str
    symptoms: str
    urgency: str
    status: str
    prefered_time: str


patient_data = pd.read_csv("data/patient.csv")

doctor_lookup = pd.read_excel("data/Doctor_lookup.xlsx")
doctor_lookup.columns = [col.strip().lower() for col in doctor_lookup.columns]
doctor_lookup.rename(columns={"doctor name": "doctor", "start time": "time"}, inplace=True)
print("Doctor_lookup columns:", doctor_lookup.columns.tolist())

medical_record = pd.read_excel("data/EMR.xlsx")
medical_record.columns = [col.strip().lower() for col in medical_record.columns]
print("EMR columns:", medical_record.columns.tolist())


def patient_intake_agent(state: State) -> State:
    updated_state = dict(state)

    prompt = ChatPromptTemplate.from_template(
        "You're a medical intake assistant. Clean and summarize patient information:\n"
        "Normalize location, summarize symptoms in clinical terms, ensure clear formatting.\n\n"
        "Name: {name}\n"
        "Date of Birth: {date_of_birth}\n"
        "Symptoms: {symptoms}\n"
        "Location: {location}"
    )

    required_fields = ["name", "date_of_birth", "location", "symptoms"]
    missing_fields = [f for f in required_fields if not state.get(f)]

    if missing_fields:
        updated_state["status"] = "missing_data"
        return updated_state

    chain = prompt | llm
    try:
        patient_details = chain.invoke({
            "name": updated_state["name"],
            "date_of_birth": updated_state["date_of_birth"],
            "location": updated_state["location"],
            "symptoms": updated_state["symptoms"]
        })
        updated_state.update({"intake_summary": patient_details.content})
    except Exception as e:
        print("⚠️ Could not parse intake response, keeping original state", e)

    updated_state["status"] = "intake_complete"
    return updated_state


def emr_lookup_agent(state: State) -> State:
    updated_state = dict(state)
    name = updated_state["name"]
    dob = updated_state["date_of_birth"]

    match = medical_record[
        (medical_record["name"].str.lower() == name.lower()) &
        (medical_record["dob"] == dob)
    ]

    if not match.empty:
        record = match.iloc[0]
        updated_state["emr_status"] = "found"
        updated_state["existing_conditions"] = record.get("condition(s)", "")
        updated_state["medications"] = record.get("medication(s)", "")
        updated_state["last_visit_date"] = str(record.get("last visit date", ""))
        updated_state["assigned_doctor"] = record.get("doctor", "")
        print(f"✅ EMR match found for {name}")
    else:
        updated_state["emr_status"] = "not_found"
        print(f"❌ No EMR record found for {name}")

    return updated_state


def scheduling_agent(state: State) -> State:
    updated_state = dict(state)
    preferred_doctor = updated_state.get("preferred_doctor", "")
    preferred_day = updated_state.get("preferred_day", "")
    preferred_time = updated_state.get("prefered_time", "")

    match = doctor_lookup[
        (doctor_lookup["doctor"].astype(str).str.lower() == preferred_doctor.lower()) &
        (doctor_lookup["day"].astype(str).str.lower() == preferred_day.lower()) &
        (doctor_lookup["time"].astype(str).str.lower() == preferred_time.lower())
    ] if all(col in doctor_lookup.columns for col in ["doctor", "day", "time"]) else pd.DataFrame()

    if not match.empty:
        updated_state["appointment_status"] = "scheduled"
        updated_state["scheduled_doctor"] = preferred_doctor
        updated_state["scheduled_day"] = preferred_day
        updated_state["scheduled_time"] = preferred_time
    else:
        updated_state["appointment_status"] = "unavailable"

    return updated_state


def insurance_verification_agent(state: State) -> State:
    updated_state = dict(state)
    urgency = updated_state.get("urgency", "").lower()

    updated_state["insurance_status"] = "verified"
    updated_state["co_pay_required"] = "waived" if urgency == "high" else "yes"

    return updated_state


def confirmation_agent(state: State) -> State:
    updated_state = dict(state)
    if updated_state.get("appointment_status") == "scheduled":
        updated_state["status"] = "confirmed"
        updated_state["confirmation_message"] = (
            f"Appointment confirmed with {updated_state['scheduled_doctor']} on "
            f"{updated_state['scheduled_day']} at {updated_state['scheduled_time']}."
        )
    else:
        updated_state["status"] = "pending_reschedule"
        updated_state["confirmation_message"] = "Preferred slot unavailable. Please choose another time."

    return updated_state


def reminder_agent(state: State) -> State:
    updated_state = dict(state)
    if updated_state.get("status") == "confirmed":
        updated_state["reminder_scheduled"] = True
        updated_state["reminder_time"] = "24 hours before appointment"
    else:
        updated_state["reminder_scheduled"] = False

    return updated_state



def generate_patient_form(llm, patient_data: dict) -> str:
    prompt = ChatPromptTemplate.from_template("""
    You are a hospital assistant. Summarize the following patient appointment request in a clear, professional tone.

    Patient details:
    {patient_data}

    Write a 2–3 sentence summary suitable for clinic staff. Include name, location, date of birth, symptoms, preferred doctor, day and time, urgency level, and current status.
    If any field is missing, mention it as "not provided".
    """)

    chain = prompt | llm
    return chain.invoke({"patient_data": patient_data}).content.strip()


workflow = StateGraph(State)
workflow.add_node("intake", patient_intake_agent)
workflow.add_node("emr_lookup", emr_lookup_agent)
workflow.add_node("scheduling", scheduling_agent)
workflow.add_node("insurance", insurance_verification_agent)
workflow.add_node("confirmation", confirmation_agent)
workflow.add_node("reminder", reminder_agent)

workflow.add_edge(START, "intake")
workflow.add_edge("intake", "emr_lookup")
workflow.add_edge("emr_lookup", "scheduling")
workflow.add_edge("scheduling", "insurance")
workflow.add_edge("insurance", "confirmation")
workflow.add_edge("confirmation", "reminder")
workflow.add_edge("reminder", END)

app = workflow.compile()


if __name__ == "__main__":
    test_state = {
        "name": "John Doe",
        "date_of_birth": "01-01-1990",
        "location": "Chennai",
        "preferred_day": "Monday",
        "preferred_doctor": "Dr. Smith",
        "symptoms": "Fever and cough",
        "urgency": "high",
        "status": "",
        "prefered_time": "10:00"
    }

    final_state = app.invoke(test_state)

    print("\n===== Final Patient Form =====\n")
    print(generate_patient_form(llm, final_state))
