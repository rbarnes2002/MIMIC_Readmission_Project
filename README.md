

\# 30-Day Hospital Readmission Prediction



\## Project Overview



This project develops a machine learning application to estimate the probability of hospital readmission within 30 days of discharge.



Using the MIMIC-IV v3.1 dataset, the project explores several machine learning approaches and develops a Long Short-Term Memory (LSTM) neural network to incorporate a patient's hospitalization history.



The final model processes up to four hospital admissions, including the current admission and up to three previous admissions.



A Streamlit application provides an interactive interface where users can enter patient demographics, current admission information, and previous hospitalization details to generate a readmission prediction.



\*\*This project is intended for educational and research purposes only. It is not a clinical decision-support tool and must not be used to make medical decisions.\*\*



\---



\## Dataset



This project uses the Medical Information Mart for Intensive Care IV (MIMIC-IV) version 3.1 dataset.



The dataset contains hospital admission records, patient demographics, diagnosis information, and discharge details. These data were used to construct a dataset for predicting 30-day hospital readmission.



\### Target Variable



The prediction target is `readmitted\_within\_30\_days`:



\- \*\*1:\*\* The patient had a qualifying inpatient readmission within 30 days of discharge.

\- \*\*0:\*\* No qualifying inpatient readmission was recorded within 30 days in MIMIC-IV.



A negative label does not necessarily mean that the patient was never readmitted. Admissions to hospitals outside the MIMIC-IV system are not captured by this dataset.



\### Dataset Preparation



The preprocessing pipeline included:



\- Filtering eligible inpatient admissions.

\- Excluding invalid hospital length-of-stay records.

\- Identifying qualifying readmissions within 30 days.

\- Constructing the binary target variable.

\- Combining admission, patient, and diagnosis information.

\- Preparing numerical and categorical features for model training.



The final dataset contained \*\*292,496 hospital admissions\*\*:



| Target | Admissions | Percentage |

|---|---:|---:|

| No qualifying readmission (0) | 246,278 | 84.2% |

| Readmitted within 30 days (1) | 46,218 | 15.8% |

| \*\*Total\*\* | \*\*292,496\*\* | \*\*100%\*\* |



\### Input Features



The final model uses 10 input features.



\*\*Numerical features\*\*



\- Patient age (`anchor\_age`)

\- Length of hospital stay (`length\_of\_stay`)

\- Number of diagnoses (`num\_diagnoses`)



\*\*Categorical features\*\*



\- Gender (`gender`)

\- Admission type (`admission\_type`)

\- Admission location (`admission\_location`)

\- Discharge location (`discharge\_location`)

\- Insurance (`insurance`)

\- Primary diagnosis code (`icd\_code`)

\- ICD version (`icd\_version`)



\---



\## Model Development



\### Patient-Level Data Splitting



The dataset was divided into training, validation, and testing partitions using a 70/15/15 split.



The split was performed at the patient level to prevent admissions from the same patient from appearing in multiple partitions.



| Partition | Admissions | Patients |

|---|---:|---:|

| Training (70%) | 203,974 | 102,862 |

| Validation (15%) | 44,060 | 22,042 |

| Testing (15%) | 44,462 | 22,042 |

| \*\*Total\*\* | \*\*292,496\*\* | \*\*146,926\*\* |



\### Feature Preprocessing



Numerical and categorical features were processed using a scikit-learn preprocessing pipeline.



The preprocessor was fitted exclusively on the training data and then applied to the validation and testing partitions to prevent data leakage.



The final processed feature representation contained 1,670 features.



\### LSTM Architecture



The final model uses a Long Short-Term Memory (LSTM) neural network to incorporate information from a patient's hospitalization history.



Each input sequence contains:



\- The current hospital admission.

\- Up to three previous hospital admissions.

\- A maximum sequence length of four admissions.



Previous admissions are ordered chronologically, from oldest to newest, with the current admission as the final entry.



Sequences shorter than four admissions are padded, and packed sequences are used so the LSTM processes only valid admissions.



The model architecture consists of:



1\. A linear projection layer that maps the processed input features to a 128-dimensional representation.

2\. A ReLU activation function.

3\. An LSTM layer with 64 hidden units.

4\. A linear output layer that produces a single prediction logit.

5\. A sigmoid function to convert the logit into a probability.



\### Training and Model Selection



Class weights were used during training to account for the imbalanced target distribution.



The best model checkpoint was selected based on validation loss. The selected model checkpoint corresponded to epoch 2.



The classification threshold was selected using validation data and set to 0.60 (60%).



\---



\## Model Evaluation



The final LSTM model was evaluated using the held-out test partition, which contained 44,462 admissions from 22,042 patients.



The classification threshold was set to 0.60 based on validation data.



\### Test Set Performance



| Metric | Result |

|---|---:|

| Accuracy | 77.35% |

| Precision | 35.65% |

| Recall | 51.38% |

| F1-score | 42.09% |

| ROC-AUC | 74.87% |



\### Evaluation Metrics



\- \*\*Accuracy:\*\* Percentage of predictions classified correctly.

\- \*\*Precision:\*\* Percentage of positive predictions that were actual positive cases.

\- \*\*Recall:\*\* Percentage of actual positive cases identified by the model.

\- \*\*F1-score:\*\* Harmonic mean of precision and recall.

\- \*\*ROC-AUC:\*\* Measures the model's ability to distinguish between positive and negative cases across classification thresholds.



The results reflect the model's performance on the held-out test partition. The relatively low precision indicates that a substantial proportion of positive predictions were false positives.



\### Limitations



\- The dataset is imbalanced, with approximately 15.8% positive cases.

\- Readmissions outside the MIMIC-IV system cannot be identified.

\- Model predictions are experimental and are not clinically validated.

\- The selected classification threshold affects the balance between precision and recall.

\- The model should not be used for clinical decision-making.



\---



\## Installation and Setup



\### Requirements



The project was developed using:



\- Python 3.11.16

\- PyTorch 2.14.0

\- Streamlit 1.67.0

\- pandas 3.0.6

\- NumPy 2.4.6

\- scikit-learn 1.9.1

\- joblib 1.6.0



\### 1. Clone the Repository



Clone the GitHub repository and create the models and data folders:



```bash

git clone https://github.com/rbarnes2002/MIMIC_Readmission_Project.git

cd MIMIC\_Readmission\_Project

```
Then you will want to create the Models/Data Folders

```bash

mkdir data
mkdir models

```


\### 2. Obtain MIMIC-IV Access



Access to MIMIC-IV v3.1 requires credentialed access through PhysioNet.



Users must complete the applicable credentialing requirements and agree to the PhysioNet Data Use Agreement (DUA).



Dataset files must be obtained directly through PhysioNet. Raw MIMIC-IV data and derived patient-level datasets are not included in this GitHub repository.



The application also requires the MIMIC-IV diagnosis dictionary file:



`d\_icd\_diagnoses.csv.gz`



Place this file in the project's `data/` directory.



\### 3. Obtain the Trained Model Artifacts



The trained model artifacts are distributed separately through PhysioNet under the applicable credentialed DUA.



The following files are required:



\- `final\_lstm\_model.pt`

\- `preprocessor\_final.joblib`

\- `model\_metadata.json`



Place these files in the project's `models/` directory.



\### 4. Install Dependencies



Install the required Python packages:



```bash

pip install -r requirements.txt

```



\### 5. Run the Streamlit Application



Launch the application from the project root directory:



```bash

streamlit run app/app.py

```



The application will open in a browser, typically at:



`http://localhost:8501`



\### Project Directory Structure



After obtaining the required files, the project should be organized as follows:



```text

MIMIC\_Readmission\_Project/

│

├── app/

│   └── app.py

│

├── data/

│   └── d\_icd\_diagnoses.csv.gz

│

├── models/

│   ├── final\_lstm\_model.pt

│   ├── preprocessor\_final.joblib

│   └── model\_metadata.json

│

├── notebooks/

│   └── readmission\_prediction.ipynb

│

├── README.md

├── requirements.txt

└── .gitignore

```



\*\*Note:\*\* The `data/` and `models/` directories and their contents are not committed to the public GitHub repository. They must be obtained separately by authorized users.

