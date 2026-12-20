# Student Dropout Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Model-EB5500?style=flat-square)
![Deployed on](https://img.shields.io/badge/Deployed%20On-Streamlit%20Cloud-0068C9?style=flat-square)

An interactive **Streamlit** web application powered by **XGBoost** that predicts the most likely **final academic outcome** (`Dropout`, `Enrolled`, or `Graduate`) based on a student's fee status, enrollment profile, and first-semester performance.

## Live Demo
- **Live Web App:** *Add your Streamlit Community Cloud URL after deployment*
- **Note:** Hosted on Streamlit Community Cloud free tier — initial cold start after inactivity may take a few seconds.

## Key Features
- **Real-Time Outcome Prediction:** Shows the predicted final outcome along with probability bars for `Dropout`, `Enrolled`, and `Graduate`.
- **Flexible Score Input:** Toggle between **Percentage (0–100)** and **SGPA (0–10)** with automatic scaling to match model training parameters.
- **Input Validation:**
  - **Hard Stop:** Blocks prediction on impossible values (e.g., passed subjects > enrolled subjects).
  - **Soft Alerts:** Flags conflicting or unusual combinations (e.g., fee status vs. debtor mismatch, or zero exams with passed subjects).
- **Quick Demo Presets:** Built-in sample actions (*Fill Sample Student*, *Fill At-Risk Sample*, *Clear Form*) for fast demos and viva walkthroughs.

## Tech Stack
| Layer | Technologies Used |
| :--- | :--- |
| **UI & App Logic** | Python, Streamlit |
| **ML Model** | XGBoost (`.ubj` native binary format) |
| **Data & Artifacts** | Pandas, NumPy, Joblib (`.joblib` feature order & class labels) |
| **Training** | Python training script / Jupyter workflow |
| **Deployment** | GitHub + Streamlit Community Cloud |

## Project Structure
```text
smart-student-retention/
├── .gitignore                      # Ignored local/environment files (venv, cache)
├── app.py                          # Streamlit UI, validation & XGBoost inference
├── dropout_features.joblib         # Feature column order & class labels metadata
├── dropout_model.ubj               # Trained XGBoost model
├── README.md                       # Project documentation
├── requirements.txt                # Python dependencies
└── student_dropout_training.py     # Model training & evaluation script