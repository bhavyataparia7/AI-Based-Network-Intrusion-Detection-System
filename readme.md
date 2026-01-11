# 🛡️ AI-Based Network Intrusion Detection System (NIDS)

An AI-powered Network Intrusion Detection System built using Python, Machine Learning, and Streamlit.  
This project detects malicious network traffic using a Random Forest classifier and provides results through an interactive web dashboard.

## 📌 Project Overview

With the rapid increase in cyber attacks such as DDoS, brute force, and port scanning, traditional security mechanisms are often insufficient.  
This project demonstrates how Machine Learning can be applied to cybersecurity to automatically detect suspicious network behavior.

The system generates synthetic network traffic data, trains a machine learning model, and classifies traffic as **Benign** or **Malicious** in real time.

## 🚀 Features

- Synthetic dataset inspired by CIC-IDS2017
- Random Forest Machine Learning model
- Interactive Streamlit web dashboard
- Adjustable training parameters
- Model performance evaluation:
  - Accuracy
  - Confusion Matrix
- Live Traffic Simulator for intrusion detection
- Clear alerts for malicious traffic

## 🧠 Machine Learning Details

- **Algorithm:** Random Forest Classifier  
- **Input Features:**
  - Destination_Port
  - Flow_Duration
  - Total_Fwd_Packets
  - Packet_Length_Mean
  - Active_Mean
- **Output Labels:**
  - 0 → Benign Traffic
  - 1 → Malicious Traffic

Attack patterns are simulated using:
- High packet count
- Very short flow duration
- Common attack ports (80, 443, 22, etc.)

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Visual Studio Code

## 📂 Project Structure
AI-Based-NIDS/
│
├── nids_main.py # Main Streamlit application
├── README.md # Project documentation


## ⚙️ Installation & Setup

### 1️⃣ Install Python
- Download Python (version 3.8 or higher) from:
  https://www.python.org/downloads/
- Make sure to check **“Add Python to PATH”** during installation.

### 2️⃣ Install Required Libraries

```bash
pip install streamlit pandas numpy scikit-learn matplotlib seaborn

