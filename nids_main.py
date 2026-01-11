import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# --- Page Configuration ---
st.set_page_config(
    page_title="AI-Based NIDS Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# --- Title and Header ---
st.title("🛡️ AI-Based Network Intrusion Detection System (NIDS)")
st.markdown("""
This dashboard simulates a Machine Learning environment for detecting network attacks. 
It generates synthetic data resembling traffic flows (inspired by CIC-IDS2017), trains a Random Forest model, and allows for real-time intrusion simulation.
""")
st.markdown("---")

# --- 1. Synthetic Data Generation ---
@st.cache_data
def generate_synthetic_data(num_samples=5000):
    """
    Generates a synthetic dataset for NIDS training.
    
    Features:
    - Destination_Port: Int
    - Flow_Duration: Float (ms)
    - Total_Fwd_Packets: Int
    - Packet_Length_Mean: Float (bytes)
    - Active_Mean: Float (activity duration)
    - Label: 0 (Benign), 1 (Malicious)
    """
    np.random.seed(42)
    
    # Benign Traffic (Label 0) - Standard behavior
    # Random ports, varying duration, moderate packet counts
    n_benign = int(num_samples * 0.7)
    benign_data = {
        'Destination_Port': np.random.randint(20, 50000, n_benign),
        'Flow_Duration': np.random.normal(5000, 2000, n_benign).clip(100), # Normal duration
        'Total_Fwd_Packets': np.random.randint(1, 50, n_benign), # Low to medium packets
        # FIX: Used np.abs() wrapper instead of .abs() method
        'Packet_Length_Mean': np.abs(np.random.normal(500, 200, n_benign)),
        'Active_Mean': np.abs(np.random.normal(100, 50, n_benign)),
        'Label': [0] * n_benign
    }

    # Malicious Traffic (Label 1) - DDoS/BruteForce behavior
    # Specific ports (e.g., 80, 443, 22), high packet count, very short duration (flooding)
    n_malicious = num_samples - n_benign
    malicious_data = {
        'Destination_Port': np.random.choice([80, 443, 8080, 22, 21], n_malicious),
        'Flow_Duration': np.random.normal(50, 20, n_malicious).clip(1), # Very short duration (flood)
        'Total_Fwd_Packets': np.random.randint(200, 2000, n_malicious), # High packet count
        # FIX: Used np.abs() wrapper instead of .abs() method
        'Packet_Length_Mean': np.abs(np.random.normal(1000, 400, n_malicious)),
        'Active_Mean': np.abs(np.random.normal(10, 5, n_malicious)),
        'Label': [1] * n_malicious
    }

    # Combine and Shuffle
    df_benign = pd.DataFrame(benign_data)
    df_malicious = pd.DataFrame(malicious_data)
    df = pd.concat([df_benign, df_malicious], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df

# Initialize Data in Session State if not present
if 'data' not in st.session_state:
    st.session_state.data = generate_synthetic_data()

df = st.session_state.data

# --- Sidebar Controls ---
st.sidebar.header("⚙️ Model Configuration")

test_size = st.sidebar.slider("Test Split Ratio", 0.1, 0.5, 0.2, 0.05)
n_estimators = st.sidebar.slider("Number of Trees (Random Forest)", 10, 200, 50, 10)

train_btn = st.sidebar.button("🚀 Train Model")

# --- 2. Model Training Logic ---
if train_btn:
    with st.spinner("Training Random Forest Classifier..."):
        # Prepare Features and Target
        X = df.drop(columns=['Label'])
        y = df['Label']
        
        # Split Data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        
        # Train Model
        clf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
        clf.fit(X_train, y_train)
        
        # Predictions
        y_pred = clf.predict(X_test)
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        # Store in Session State
        st.session_state.model = clf
        st.session_state.metrics = {'accuracy': acc, 'confusion_matrix': cm}
        st.session_state.trained = True
        
        st.success("Model Trained Successfully!")

# --- 3. Dashboard Display ---

# Row 1: Dataset Overview
st.subheader("📊 Dataset Overview (Synthetic)")
col1, col2 = st.columns([2, 1])

with col1:
    st.dataframe(df.head(10), use_container_width=True)
    st.caption(f"Total Samples: {len(df)} | Features: {len(df.columns)-1}")

with col2:
    label_counts = df['Label'].value_counts()
    fig, ax = plt.subplots(figsize=(4, 3))
    colors = ['#66b3ff', '#ff9999'] # Blue for benign, Red for malicious
    ax.pie(label_counts, labels=['Benign (0)', 'Malicious (1)'], autopct='%1.1f%%', startangle=90, colors=colors)
    ax.axis('equal')
    st.pyplot(fig)

st.markdown("---")

# Row 2: Model Performance (Only if model is trained)
if 'trained' in st.session_state and st.session_state.trained:
    st.subheader("📈 Model Performance Metrics")
    
    m_col1, m_col2 = st.columns(2)
    
    with m_col1:
        st.metric(label="Model Accuracy", value=f"{st.session_state.metrics['accuracy']:.2%}")
        st.info(f"Configuration: {n_estimators} Trees, {test_size*100}% Test Split")
        
    with m_col2:
        st.write("Confusion Matrix")
        cm = st.session_state.metrics['confusion_matrix']
        fig_cm, ax_cm = plt.subplots(figsize=(5, 3))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                    xticklabels=['Benign', 'Malicious'], 
                    yticklabels=['Benign', 'Malicious'])
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        st.pyplot(fig_cm)
    
    st.markdown("---")

# --- 4. Live Traffic Simulator ---
st.subheader("🕵️ Live Traffic Simulator")
st.markdown("Manually input packet details to test the intrusion detection system.")

if 'trained' not in st.session_state or not st.session_state.trained:
    st.warning("⚠️ Please train the model using the sidebar button first!")
else:
    # Input Form
    with st.form("simulation_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            in_dest_port = st.number_input("Destination Port", min_value=0, max_value=65535, value=80)
            in_flow_dur = st.number_input("Flow Duration (ms)", min_value=0.0, value=50.0)
        with c2:
            in_fwd_pkts = st.number_input("Total Fwd Packets", min_value=0, value=250)
            in_pkt_len = st.number_input("Packet Length Mean", min_value=0.0, value=1000.0)
        with c3:
            in_active_mean = st.number_input("Active Mean", min_value=0.0, value=10.0)
        
        # Submit Button
        predict_btn = st.form_submit_button("🔍 Analyze Traffic")
    
    # Prediction Logic
    if predict_btn:
        # Prepare input array
        input_data = np.array([[in_dest_port, in_flow_dur, in_fwd_pkts, in_pkt_len, in_active_mean]])
        
        # Convert to DataFrame to match feature names (avoids warnings)
        input_df = pd.DataFrame(input_data, columns=['Destination_Port', 'Flow_Duration', 'Total_Fwd_Packets', 'Packet_Length_Mean', 'Active_Mean'])
        
        prediction = st.session_state.model.predict(input_df)[0]
        prob = st.session_state.model.predict_proba(input_df)[0]
        
        st.write("### Analysis Result:")
        
        if prediction == 1:
            st.error(f"🚨 **MALICIOUS TRAFFIC DETECTED**")
            st.write(f"Confidence: **{prob[1]:.2%}** match for Attack pattern.")
            st.markdown("Recommendation: **Block IP immediately and log incident.**")
        else:
            st.success(f"✅ **BENIGN TRAFFIC (SAFE)**")
            st.write(f"Confidence: **{prob[0]:.2%}** match for Normal traffic.")
            st.markdown("Recommendation: **No action required.**")

# --- Footer ---
st.markdown("---")
st.caption("AI-Based Network Intrusion Detection System | Built with Streamlit & Scikit-Learn")