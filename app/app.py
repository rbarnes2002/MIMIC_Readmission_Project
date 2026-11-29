import streamlit as st
import torch
import torch.nn as nn
import joblib
import json
import pandas as pd
import numpy as np
from pathlib import Path

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"
DATA_DIR = PROJECT_DIR / "data"

# LSTM architecture
class ReadmissionLSTM(nn.Module):
    def __init__(self, input_size, projection_size=128, hidden_size=64):
        super(ReadmissionLSTM, self).__init__()

        self.projection = nn.Linear(input_size, projection_size)
        self.relu = nn.ReLU()

        self.lstm = nn.LSTM(
            input_size=projection_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x, lengths):
        x = self.relu(self.projection(x))

        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, cell) = self.lstm(packed)

        return self.output(hidden[-1]).squeeze(1)


# Load saved files
@st.cache_resource
def load_model():

    with open(MODELS_DIR / "model_metadata.json", "r") as f:
        metadata = json.load(f)

    preprocessor = joblib.load(
        MODELS_DIR / "preprocessor_final.joblib"
    )

    checkpoint = torch.load(
        MODELS_DIR / "final_lstm_model.pt",
        map_location="cpu",
        weights_only=True
    )

    model = ReadmissionLSTM(
        input_size=checkpoint["input_size"],
        projection_size=checkpoint["projection_size"],
        hidden_size=checkpoint["hidden_size"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, preprocessor, metadata

@st.cache_data
def load_diagnoses():
    diagnoses = pd.read_csv(
        DATA_DIR / "d_icd_diagnoses.csv.gz",
        dtype={"icd_code": str, "icd_version": str}
    )

    diagnoses = diagnoses.dropna(
        subset=["icd_code", "icd_version", "long_title"]
    )

    diagnoses["display"] = (
        diagnoses["long_title"]
        + " (ICD-"
        + diagnoses["icd_version"]
        + ")"
    )

    diagnoses = diagnoses.drop_duplicates(
        subset=["icd_code", "icd_version"]
    )

    return diagnoses.sort_values("display")


def render_admission_form(prefix, title, diagnosis_data):
    """
    Collect the information for one hospital admission.
    The patient age and gender are collected separately.
    """

    st.subheader(title)

    admission_type = st.selectbox(
        "Type of admission",
        [
            "DIRECT EMER.",
            "ELECTIVE",
            "EW EMER.",
            "SURGICAL SAME DAY ADMISSION",
            "URGENT"
        ],
        format_func=lambda x: {
            "DIRECT EMER.": "Direct emergency",
            "ELECTIVE": "Elective",
            "EW EMER.": "Emergency room",
            "SURGICAL SAME DAY ADMISSION": "Same-day surgery",
            "URGENT": "Urgent"
        }[x],
        key=f"{prefix}_admission_type"
    )

    admission_location = st.selectbox(
        "Where did the patient come from?",
        [
            "AMBULATORY SURGERY TRANSFER",
            "CLINIC REFERRAL",
            "EMERGENCY ROOM",
            "INFORMATION NOT AVAILABLE",
            "INTERNAL TRANSFER TO OR FROM PSYCH",
            "PACU",
            "PHYSICIAN REFERRAL",
            "PROCEDURE SITE",
            "TRANSFER FROM HOSPITAL",
            "TRANSFER FROM SKILLED NURSING FACILITY",
            "Unknown",
            "WALK-IN/SELF REFERRAL"
        ],
        key=f"{prefix}_admission_location"
    )

    discharge_location = st.selectbox(
        "Where was the patient discharged to?",
        [
            "AGAINST ADVICE",
            "ASSISTED LIVING",
            "CHRONIC/LONG TERM ACUTE CARE",
            "DIED",
            "HEALTHCARE FACILITY",
            "HOME",
            "HOME HEALTH CARE",
            "HOSPICE",
            "OTHER FACILITY",
            "PSYCH FACILITY",
            "REHAB",
            "SKILLED NURSING FACILITY",
            "Unknown"
        ],
        key=f"{prefix}_discharge_location"
    )

    insurance = st.selectbox(
        "Insurance type",
        [
            "Medicaid",
            "Medicare",
            "No charge",
            "Other",
            "Private",
            "Unknown"
        ],
        key=f"{prefix}_insurance"
    )

    length_of_stay = st.number_input(
        "Length of hospital stay (days)",
        min_value=0.0,
        max_value=321.58,
        value=5.0,
        step=0.5,
        key=f"{prefix}_length_of_stay"
    )

    num_diagnoses = st.number_input(
        "Number of diagnoses",
        min_value=0,
        max_value=57,
        value=10,
        step=1,
        key=f"{prefix}_num_diagnoses"
    )

    st.write("**Primary Diagnosis**")

    # Search for a diagnosis
    with st.form(key=f"{prefix}_diagnosis_search_form"):
        diagnosis_query = st.text_input(
            "Search by diagnosis name or ICD code",
            placeholder="e.g. diabetes, heart failure...",
            key=f"{prefix}_diagnosis_query"
        )

        search_submitted = st.form_submit_button("Search diagnoses")

    matches_key = f"{prefix}_diagnosis_matches"

    if search_submitted:
        if diagnosis_query.strip():
            query = diagnosis_query.strip()

            matches = diagnosis_data[
                diagnosis_data["long_title"].str.contains(
                    query, case=False, na=False, regex=False
                )
                | diagnosis_data["icd_code"].str.contains(
                    query, case=False, na=False, regex=False
                )
            ].head(50)

            st.session_state[matches_key] = matches.to_dict("records")
        else:
            st.session_state[matches_key] = []

    matches = st.session_state.get(matches_key, [])

    selected_diagnosis = None

    if matches:
        match_displays = [row["display"] for row in matches]

        selected_diagnosis = st.selectbox(
            "Select the primary diagnosis",
            options=match_displays,
            index=None,
            placeholder="Choose a diagnosis...",
            key=f"{prefix}_diagnosis_selection"
        )

    elif matches == [] and search_submitted:
        st.warning("No matching diagnoses found. Try another search.")

    # Retrieve the selected ICD code and version
    icd_code = None
    icd_version = None

    if selected_diagnosis is not None:
        diagnosis_row = next(
            row for row in matches
            if row["display"] == selected_diagnosis
        )

        icd_code = str(diagnosis_row["icd_code"])
        icd_version = str(diagnosis_row["icd_version"])

    return {
    "admission_type": admission_type,
    "admission_location": admission_location,
    "discharge_location": discharge_location,
    "insurance": insurance,
    "length_of_stay": length_of_stay,
    "num_diagnoses": num_diagnoses,
    "icd_code": icd_code,
    "icd_version": icd_version,
    "diagnosis_display": selected_diagnosis,
    "diagnosis_selected": (
        icd_code is not None and icd_version is not None
    )
}


# Patient-facing application
st.set_page_config(
    page_title="30-Day Hospital Readmission Prediction",
    page_icon="🏥",
    layout="centered"
)

st.title("30-Day Hospital Readmission Prediction")

st.write(
    "Enter the patient's hospital information below "
    "to estimate the likelihood of readmission within 30 days."
)

st.info(
    "This application is an educational research prototype "
    "and is not intended for clinical decision-making."
)

try:
    model, preprocessor, metadata = load_model()
    st.success("Prediction model loaded successfully!")

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

st.header("1. Patient Information")


age = st.number_input(
    "Patient age",
    min_value=18,
    max_value=91,
    value=65,
    step=1,
    help="Enter the patient's age in years.",
    key="patient_age"
)

gender = st.selectbox(
    "Gender",
    options=["F", "M"],
    format_func=lambda x: "Female" if x == "F" else "Male",
    key="patient_gender"
)


st.header("2. Current Hospital Stay")


# Load diagnosis dictionary
try:
    diagnosis_data = load_diagnoses()
except Exception as e:
    st.error(f"Could not load diagnosis dictionary: {e}")
    st.stop()


# CURRENT HOSPITAL STAY
current_admission = render_admission_form(
    prefix="current",
    title="Current Admission Details",
    diagnosis_data=diagnosis_data
)


# PREVIOUS HOSPITAL ADMISSIONS
st.header("3. Previous Hospital Admissions")

st.caption(
    "Enter previous admissions in chronological order, starting with "
    "the oldest admission and ending with the most recent. The current "
    "admission is treated as the newest."
)

previous_admission_count = st.radio(
    "How many previous hospital admissions would you like to enter?",
    options=[0, 1, 2, 3],
    horizontal=True,
    format_func=lambda x: (
        "No previous admissions" if x == 0
        else f"{x} previous admission{'s' if x > 1 else ''}"
    ),
    key="previous_admission_count"
)


# Display the selected number of previous admissions
previous_admissions = []

for i in range(previous_admission_count):
    with st.expander(
        f"Previous Admission {i + 1}",
        expanded=True
    ):
        admission = render_admission_form(
            prefix=f"previous_{i + 1}",
            title=f"Admission {i + 1} Details",
            diagnosis_data=diagnosis_data
        )

        previous_admissions.append(admission)


# Patient information review
st.divider()
st.header("4. Review Patient Information")

st.subheader("Patient Details")
col1, col2 = st.columns(2)
with col1:
    st.write(f"**Age:** {age}")
with col2:
    st.write(f"**Gender:** {'Female' if gender == 'F' else 'Male'}")

st.subheader("Current Admission")
st.write(f"**Admission type:** {current_admission['admission_type']}")
st.write(f"**Admission location:** {current_admission['admission_location']}")
st.write(f"**Discharge location:** {current_admission['discharge_location']}")
st.write(f"**Insurance:** {current_admission['insurance']}")
st.write(f"**Length of stay:** {current_admission['length_of_stay']} days")
st.write(f"**Number of diagnoses:** {current_admission['num_diagnoses']}")
st.write(f"**Primary diagnosis:** {current_admission['diagnosis_display']}")

if previous_admissions:
    st.subheader("Previous Admissions")
    for i, admission in enumerate(previous_admissions, start=1):
        with st.expander(f"Previous Admission {i}"):
            st.write(f"**Admission type:** {admission['admission_type']}")
            st.write(f"**Admission location:** {admission['admission_location']}")
            st.write(f"**Discharge location:** {admission['discharge_location']}")
            st.write(f"**Insurance:** {admission['insurance']}")
            st.write(f"**Length of stay:** {admission['length_of_stay']} days")
            st.write(f"**Number of diagnoses:** {admission['num_diagnoses']}")
            st.write(f"**Primary diagnosis:** {admission['diagnosis_display']}")
else:
    st.write("No previous admissions entered.")

# PREDICTION

st.divider()
st.header("5. Predict Readmission")

st.write(
    "Review the information above, then select the button "
    "to estimate the probability of readmission within 30 days."
)

if st.button("Predict Readmission Risk", type="primary"):

        # Validate patient and admission information
    validation_errors = []

    if not 18 <= age <= 91:
        validation_errors.append("Patient age must be between 18 and 91.")

    if not current_admission["diagnosis_selected"]:
        validation_errors.append(
            "Please select a primary diagnosis for the current admission."
        )

    for i, admission in enumerate(previous_admissions, start=1):
        if not admission["diagnosis_selected"]:
            validation_errors.append(
                f"Please select a primary diagnosis for previous admission {i}."
            )

    if validation_errors:
        for error in validation_errors:
            st.error(error)
        st.stop()

    # Put previous admissions in chronological order,
    # followed by the current admission.
    all_admissions = previous_admissions + [current_admission]

    # Check that every admission has a selected primary diagnosis.
    missing_diagnoses = [
        i + 1
        for i, admission in enumerate(all_admissions)
        if admission["icd_code"] is None
        or admission["icd_version"] is None
    ]

    if missing_diagnoses:
        st.error(
            "Please select a primary diagnosis for every admission "
            "before making a prediction."
        )

    else:
        try:
            # Build one model input row per admission.
            admission_rows = []

            for admission in all_admissions:
                row = {
                    "anchor_age": age,
                    "length_of_stay": admission["length_of_stay"],
                    "num_diagnoses": admission["num_diagnoses"],
                    "gender": gender,
                    "admission_type": admission["admission_type"],
                    "admission_location": admission["admission_location"],
                    "discharge_location": admission["discharge_location"],
                    "insurance": admission["insurance"],
                    "icd_code": admission["icd_code"],
                    "icd_version": admission["icd_version"]
                }

                admission_rows.append(row)

            # Match the feature order used during training.
            input_features = metadata["input_features"]

            input_df = pd.DataFrame(
                admission_rows,
                columns=input_features
            )

            # Apply the saved preprocessing pipeline.
            processed = preprocessor.transform(input_df)

            # Convert sparse output to a dense NumPy array if needed.
            if hasattr(processed, "toarray"):
                processed = processed.toarray()

            processed = np.asarray(processed, dtype=np.float32)

            # Create the four-position sequence.
            max_length = metadata["max_sequence_length"]
            sequence_length = len(admission_rows)
            feature_count = processed.shape[1]

            sequence = np.zeros(
                (max_length, feature_count),
                dtype=np.float32
            )

            sequence[:sequence_length] = processed

            # Convert to PyTorch tensors.
            input_tensor = torch.tensor(
                sequence,
                dtype=torch.float32
            ).unsqueeze(0)

            lengths_tensor = torch.tensor(
                [sequence_length],
                dtype=torch.long
            )

            # Run the LSTM.
            with torch.no_grad():
                logits = model(input_tensor, lengths_tensor)
                probability = torch.sigmoid(logits).item()

            # Apply the threshold selected during validation.
            threshold = metadata["classification_threshold"]
            prediction = probability >= threshold

            
            # DISPLAY THE RESULT

            st.divider()
            st.subheader("Prediction Results")

            probability_percent = probability * 100
            threshold_percent = threshold * 100

            with st.container(border=True):

                st.markdown("### Estimated 30-Day Readmission Probability")

                st.metric(
                    label="Model estimate",
                    value=f"{probability_percent:.1f}%"
                )

                st.progress(float(probability))

                st.caption(
                    "This percentage is the probability produced by "
                    "the model, not a guarantee of what will happen."
                )

                st.divider()

                if prediction:
                    st.warning(
                        f"Positive classification: The model's estimated "
                        f"probability is at or above the "
                        f"{threshold_percent:.0f}% classification threshold."
                    )

                    st.write(
                        "The model classified this admission as positive "
                        "for 30-day readmission."
                    )

                else:
                    st.info(
                        f"Negative classification: The model's estimated "
                        f"probability is below the "
                        f"{threshold_percent:.0f}% classification threshold."
                    )

                    st.write(
                        "The model classified this admission as negative "
                        "for 30-day readmission. This does not mean "
                        "readmission is impossible."
                    )

                st.divider()

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Classification threshold",
                        f"{threshold_percent:.0f}%"
                    )

                with col2:
                    st.metric(
                        "Admissions analyzed",
                        sequence_length
                    )

            st.caption(
                "Research prototype using MIMIC-IV data. Predictions are "
                "experimental and should not be used for clinical "
                "decision-making."
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")
