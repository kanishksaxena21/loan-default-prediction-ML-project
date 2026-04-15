import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# --- PAGE CONFIG ---
st.set_page_config(page_title="Credit Risk AI", layout="centered")
st.title("🛡️ Smart Credit Risk Engine")

# --- STEP 1: LOAD & TRAIN ---
@st.cache_resource
def get_trained_pipeline():
    # Load and Clean
    df = pd.read_csv('credit_risk_dataset.csv')
    
    # Handle missing values for key features
    df['person_emp_length'] = df['person_emp_length'].fillna(df['person_emp_length'].median())
    df['loan_int_rate'] = df['loan_int_rate'].fillna(df['loan_int_rate'].median())
    
    # Filter outliers (Age < 100 and Employment < 60 years)
    df = df[(df['person_age'] < 100) & (df['person_emp_length'] < 60)]
    
    # Separate Features and Target
    X = df.drop('loan_status', axis=1)
    y = df['loan_status']
    
    # Define Column groupings
    numeric_cols = [
        'person_age', 'person_income', 'person_emp_length', 
        'loan_amnt', 'loan_int_rate', 'loan_percent_income', 
        'cb_person_cred_hist_length'
    ]
    categorical_cols = [
        'person_home_ownership', 'loan_intent', 
        'loan_grade', 'cb_person_default_on_file'
    ]
    
    # Preprocessing Pipeline
    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])
    
    # Full Model Pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators=100, 
            class_weight='balanced', 
            random_state=42
        ))
    ])
    
    return pipeline.fit(X, y)

# Initialize Training
with st.spinner("Bhai, model train ho raha hai... bas ek minute."):
    pipeline = get_trained_pipeline()

# --- STEP 2: INPUT FIELDS ---
st.subheader("Applicant Information")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 18, 100, 25)
    income = st.number_input("Annual Income ($)", min_value=1, value=50000)
    home = st.selectbox("Home Ownership", ['RENT', 'MORTGAGE', 'OWN', 'OTHER'])
    emp_len = st.number_input("Employment Length (Years)", 0, 50, 2)

with col2:
    loan_amt = st.number_input("Loan Amount ($)", min_value=1, value=10000)
    intent = st.selectbox("Purpose", [
        'PERSONAL', 'EDUCATION', 'MEDICAL', 'VENTURE', 
        'HOME IMPROVEMENT', 'DEBTCONSOLIDATION'
    ])
    grade = st.selectbox("Grade", ['A', 'B', 'C', 'D', 'E', 'F', 'G'])
    rate = st.number_input("Interest Rate (%)", 0.0, 30.0, 11.0)

# --- STEP 3: PREDICTION ---
if st.button("Analyze Risk"):
    # Create prediction dataframe with matching column names
    input_df = pd.DataFrame([{
        'person_age': age, 
        'person_income': income,
        'person_home_ownership': home, 
        'person_emp_length': emp_len,
        'loan_intent': intent, 
        'loan_grade': grade,
        'loan_amnt': loan_amt, 
        'loan_int_rate': rate,
        'loan_percent_income': loan_amt / income,
        'cb_person_default_on_file': 'N', 
        'cb_person_cred_hist_length': 5
    }])
    
    # Calculate probability of default (class 1)
    prob = pipeline.predict_proba(input_df)[0, 1]
    
    st.divider()
    if prob > 0.5:
        st.error(f"### Result: REJECTED (Risk Score: {prob:.2%})")
    else:
        st.success(f"### Result: APPROVED (Risk Score: {prob:.2%})")