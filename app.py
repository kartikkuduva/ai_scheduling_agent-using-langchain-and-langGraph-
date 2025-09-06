


import streamlit as st
from src.agent_scheduling import app, llm, generate_patient_form  # make sure generate_patient_form is defined

# ======================
# Page Setup
# ======================
st.set_page_config(page_title="AI Scheduling Agent", page_icon="🩺")

# ======================
# Custom Styling
# ======================
# st.markdown("""
# <style>
# body {
#     background-color: #f0f8ff; /* AliceBlue */
# }
# header, .reportview-container .main {
#     background-color: #f0f8ff;
# }
# .block-container {
#     padding: 2rem;
#     background-color: #ffffff;
#     border-radius: 10px;
#     box-shadow: 0 0 10px rgba(0,0,0,0.05);
# }
# h1, h2, h3 {
#     color: #2c3e50;
# }
# label {
#     font-weight: 600;
# }
# </style>
# """, unsafe_allow_html=True)

# ======================
# Custom Styling
# ======================
st.markdown("""
<style>
body {
    background-color: #f0fff0; /* Honeydew */
}
header, .reportview-container .main {
    background-color: #f0fff0;
}
.block-container {
    padding: 2rem;
    background-color: #ffffff;
    border-radius: 10px;
    box-shadow: 0 0 10px rgba(0,0,0,0.05);
}
h1, h2, h3 {
    color: #2c3e50;
}
label {
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


# ======================
# Clinic Branding
# ======================
st.markdown("""
# 🏥 MediCare Allergy & Wellness Center  
**456 Healthcare Boulevard, Suite 300**  
📞 **Phone:** (555) 123-4567  
""")
st.markdown("---")
st.subheader("📝 New Patient Intake Form")

# ======================
# Doctor Options
# ======================
doctor_options = [
    "Dr. Arun", "Dr Ajay", "Dr vijay", "Dr Vikram", "Dr kartik", "Dr Anu", "Dr Vikjay"
]

# ======================
# Intake Form
# ======================
with st.form("appointment_form"):
    name = st.text_input("Patient Name")
    dob = st.text_input("Date of Birth (DD-MM-YYYY)")
    location = st.text_input("Location")
    symptoms = st.text_area("Describe your symptoms")
    preferred_doctor = st.selectbox("Preferred Doctor", doctor_options)
    preferred_day = st.selectbox("Preferred Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
    preferred_time = st.time_input("Preferred Time")
    urgency = st.radio("Urgency Level", ["Low", "Medium", "High"], horizontal=True)
    submitted = st.form_submit_button("Submit")

# ======================
# Agent Invocation
# ======================
if submitted:
    test_state = {
        "name": name,
        "date_of_birth": dob,
        "location": location,
        "symptoms": symptoms,
        "preferred_doctor": preferred_doctor,
        "preferred_day": preferred_day,
        "prefered_time": preferred_time.strftime("%H:%M"),
        "urgency": urgency.lower(),
        "status": ""
    }

    with st.spinner("Running agent workflow..."):
        final_state = app.invoke(test_state)

    # ======================
    # Patient Form Summary via LLM
    # ======================
    summary = generate_patient_form(llm, final_state)

    st.success("✅ Workflow Complete")
    st.subheader("📋 Appointment Summary")
    st.markdown(summary)




