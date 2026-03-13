import streamlit as st
import pandas as pd
import joblib

# -------------------------------------------------------------------
# 1. Page Configuration (Wide Layout)
# -------------------------------------------------------------------
st.set_page_config(page_title="Smart Loan Evaluator", layout="wide")

# -------------------------------------------------------------------
# 2. Load the Model
# -------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("project_1_model.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# -------------------------------------------------------------------
# 3. Main Header
# -------------------------------------------------------------------
st.title("🚀 Smart Loan Evaluator")
st.markdown("Fill out the application on the left, and view the AI's instant decision on the right.")
st.markdown("---")

# -------------------------------------------------------------------
# 4. SPLIT SCREEN LAYOUT
# -------------------------------------------------------------------
# This divides the screen into two halves. Left is a bit wider (1.5) than right (1.0)
col_input, col_result = st.columns([1.5, 1.0], gap="large")

# ==========================================
# LEFT SIDE: INPUT FORM
# ==========================================
with col_input:
    st.subheader("📝 Application Form")
    
    st.markdown("**Personal Details**")
    row1_col1, row1_col2, row1_col3 = st.columns(3)
    with row1_col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    with row1_col2:
        married = st.selectbox("Married", ["Yes", "No"])
        self_employed = st.selectbox("Self Employed", ["Yes", "No"])
    with row1_col3:
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    st.markdown("---")
    
    st.markdown("**Financial Details**")
    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        applicant_income = st.number_input("Applicant Income ($)", min_value=0, value=5000, step=500)
        loan_amount = st.number_input("Loan Amount (in thousands)", min_value=0, value=150, step=10)
    with row2_col2:
        coapplicant_income = st.number_input("Co-Applicant Income ($)", min_value=0, value=0, step=500)
        loan_amount_term = st.number_input("Loan Term (Days)", min_value=0, value=360, step=12)
    
    st.markdown("---")
    
    st.markdown("**Credit Assessment**")
    # Fixed the credit history to be a clear, simple radio button
    credit_choice = st.radio(
        "Credit History Rating", 
        ["Good History", "Poor / No History"], 
        horizontal=True
    )
    # Translate the choice into the 1.0 or 0.0 the model needs
    credit_history = 1.0 if credit_choice == "Good History" else 0.0


# ==========================================
# RIGHT SIDE: PREDICTION & RESULTS
# ==========================================
with col_result:
    st.subheader("📊 Evaluation & Results")
    
    # 5. Prediction Logic Dictionary
    encoded_data = {
        "one_hot__Gender_Female": 1 if gender == "Female" else 0,
        "one_hot__Gender_Male": 1 if gender == "Male" else 0,
        "one_hot__Dependents_0": 1 if dependents == "0" else 0,
        "one_hot__Dependents_1": 1 if dependents == "1" else 0,
        "one_hot__Dependents_2": 1 if dependents == "2" else 0,
        "one_hot__Dependents_3+": 1 if dependents == "3+" else 0,
        "one_hot__Married_No": 1 if married == "No" else 0,
        "one_hot__Married_Yes": 1 if married == "Yes" else 0,
        "one_hot__Education_Graduate": 1 if education == "Graduate" else 0,
        "one_hot__Education_Not Graduate": 1 if education == "Not Graduate" else 0,
        "one_hot__Self_Employed_No": 1 if self_employed == "No" else 0,
        "one_hot__Self_Employed_Yes": 1 if self_employed == "Yes" else 0,
        "one_hot__Property_Area_Rural": 1 if property_area == "Rural" else 0,
        "one_hot__Property_Area_Semiurban": 1 if property_area == "Semiurban" else 0,
        "one_hot__Property_Area_Urban": 1 if property_area == "Urban" else 0,
        "remainder__ApplicantIncome": applicant_income,
        "remainder__CoapplicantIncome": coapplicant_income,
        "remainder__LoanAmount": loan_amount,
        "remainder__Loan_Amount_Term": loan_amount_term,
        "remainder__Credit_History": credit_history
    }

    input_data = pd.DataFrame([encoded_data])

    try:
        expected_columns = model.feature_names_in_
        input_data = input_data[expected_columns]
    except AttributeError:
        pass

    # The button lives on the right side now
    if st.button("Evaluate Application Now", type="primary", use_container_width=True):
        
        with st.spinner("Analyzing data..."):
            try:
                prediction = model.predict(input_data)
                
                # Show the decision big and bold
                st.markdown("<br>", unsafe_allow_html=True)
                if prediction[0] == 1 or str(prediction[0]).upper() == 'Y':
                    st.success("## ✅ Application Approved")
                    st.balloons()
                else:
                    st.error("## ❌ Application Declined")
                
                # Show confidence
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(input_data)
                    confidence = proba[0][1] * 100 if (prediction[0] == 1 or str(prediction[0]).upper() == 'Y') else proba[0][0] * 100
                    st.info(f"**AI Confidence Score:** {confidence:.1f}%")

                st.markdown("---")
                
                # Show the calculated metrics
                total_income = applicant_income + coapplicant_income
                loan_income_ratio = (loan_amount / total_income) * 100 if total_income > 0 else 0
                
                st.markdown("**Financial Summary**")
                m1, m2 = st.columns(2)
                m1.metric("Total Household Income", f"${total_income:,}")
                m2.metric("Debt/Income Ratio", f"{loan_income_ratio:.1f}%")
                
                st.markdown("---")
                
                # Feature Importance Chart natively rendered
                st.markdown("**Key Decision Drivers**")
                try:
                    importances = model.feature_importances_
                    clean_features = [f.replace("remainder__", "").replace("one_hot__", "") for f in input_data.columns]
                    
                    feat_df = pd.DataFrame({"Importance": importances}, index=clean_features)
                    feat_df = feat_df.sort_values(by="Importance", ascending=False).head(5) # Top 5 to save space
                    
                    st.bar_chart(feat_df)
                except Exception:
                    pass
                    
            except Exception as e:
                st.error(f"Prediction Error: {e}")