import streamlit as st
import numpy as np
import pickle
import base64
import matplotlib.pyplot as plt

# -------------------------------
# 🎨 Background + CSS
# -------------------------------
def set_bg(image_file):
    with open(image_file, "rb") as file:
        encoded = base64.b64encode(file.read()).decode()

    st.markdown(f"""
    <style>
    .stApp {{
        background-image: url("data:image/png;base64,{encoded}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        font-family: 'Segoe UI', sans-serif;
    }}

    .result-card {{
        background: linear-gradient(135deg, rgba(30,58,138,0.9), rgba(15,23,42,0.95));
        padding: 35px;
        border-radius: 25px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: 20px;
        box-shadow: 0px 0px 30px rgba(0,0,0,0.6);
    }}

    .result-text {{
        color: #f8fafc;
        font-size: 30px;
        font-weight: bold;
    }}

    .confidence {{
        color: #cbd5e1;
        font-size: 18px;
        margin-top: 8px;
    }}

    .factor-card {{
        background: rgba(15,23,42,0.85);
        border-left: 5px solid #ef4444;
        padding: 14px;
        border-radius: 10px;
        margin: 10px 0;
        color: #e2e8f0;
        font-size: 16px;
        transition: 0.3s;
    }}

    .factor-card:hover {{
        transform: scale(1.03);
        background: rgba(30,41,59,0.95);
    }}

    .stButton>button {{
        background: linear-gradient(90deg,#3b82f6,#2563eb);
        color: white;
        border-radius: 12px;
        height: 45px;
        width: 180px;
        border: none;
        font-weight: bold;
    }}

    .stButton>button:hover {{
        background: linear-gradient(90deg,#2563eb,#1d4ed8);
    }}
    </style>
    """, unsafe_allow_html=True)

set_bg("back.png")

# -------------------------------
# 🤖 Load Model
# -------------------------------
model = pickle.load(open("model.pkl", "rb"))
le = pickle.load(open("encoder.pkl", "rb"))

# -------------------------------
# 🏷️ Title
# -------------------------------
st.title("Detect Fake Business Pages")

# -------------------------------
# 📥 Inputs
# -------------------------------
col1, col2 = st.columns(2)

with col1:
    followers = st.number_input("Followers", min_value=0)
    posts = st.number_input("Posts", min_value=0)
    verified = st.selectbox("Verified", ["No", "Yes"])

with col2:
    following = st.number_input("Following", min_value=0)
    age = st.number_input("Account Age (months)", min_value=0)
    platform = st.selectbox("Platform", list(le.classes_))

verified_val = 1 if verified == "Yes" else 0
platform_val = le.transform([platform])[0]
follow_ratio = followers / (following + 1)

# -------------------------------
# 🚀 Prediction
# -------------------------------
if st.button("Check Authenticity"):

    features = np.array([[followers, following, follow_ratio, posts, age, verified_val, platform_val]])

    prediction = model.predict(features)[0]
    prob = model.predict_proba(features)[0][prediction]

    label = "Real Business Page" if prediction == 0 else "Fake Business Page"

    # Layout
    colA, colB = st.columns([2,1])

    # Result Card
    with colA:
        st.markdown(f"""
        <div class="result-card">
            <div>
                <div class="result-text">{label}</div>
                <div class="confidence">Confidence: {prob*100:.2f}%</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Donut Chart
    with colB:
        fig, ax = plt.subplots()

        color_main = "#22c55e" if prediction == 0 else "#ef4444"

        ax.pie(
            [prob, 1 - prob],
            colors=[color_main, "#1e293b"],
            wedgeprops=dict(width=0.4)
        )

        ax.text(0, 0, f"{prob*100:.2f}%", ha='center', va='center', fontsize=14, color='white')

        fig.patch.set_facecolor('none')
        ax.set_facecolor('none')

        st.pyplot(fig)

    # -------------------------------
    # 🔑 Key Factors
    # -------------------------------
    st.subheader("Key Factors Influencing Prediction")

    factors = []

    if followers < 100:
        factors.append("Low Followers")
    if follow_ratio < 0.5:
        factors.append("Low Follow Ratio")
    if posts < 10:
        factors.append("Low Posts")
    if age < 30:
        factors.append("New Account")
    if verified_val == 0:
        factors.append("Not Verified")

    if factors:
        for f in factors:
            st.markdown(f"<div class='factor-card'>⚠️ {f}</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='factor-card'>✅ Strong profile, no major risk factors</div>", unsafe_allow_html=True)

    # -------------------------------
    # 📄 Download Report
    # -------------------------------
    report = f"""
Prediction: {label}
Confidence: {prob*100:.2f}%
Factors: {', '.join(factors)}
"""
    st.download_button("Download Report", report, file_name="report.txt")

# -------------------------------
# 🔄 Reset
# -------------------------------
if st.button("Reset"):
    st.rerun()