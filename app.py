import streamlit as st
import pandas as pd
import os
import pdfplumber
from sentence_transformers import SentenceTransformer, util
import nltk
from nltk.corpus import stopwords
import string

# ----------------------------
# APP CONFIG
# ----------------------------
st.set_page_config(page_title="AI Resume Screening System", layout="wide")

st.title("📄 AI Resume Screening System")
st.caption("AI-powered Resume Screening + Ranking System")

os.makedirs("resumes", exist_ok=True)
DATA_FILE = "data.csv"

# ----------------------------
# LOAD MODEL
# ----------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

nltk.download('stopwords', quiet=True)

# ----------------------------
# PREPROCESS
# ----------------------------
def preprocess(text):
    text = text.lower()
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    words = [w for w in words if w not in string.punctuation]
    return " ".join(words)

# ----------------------------
# EXTRACT PDF TEXT
# ----------------------------
def extract_text(file_path):
    text = ""
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
    except:
        text = ""
    return text

# ----------------------------
# AI SCORE
# ----------------------------
def calculate_score(resume_text, jd_text):
    emb1 = model.encode(resume_text, convert_to_tensor=True)
    emb2 = model.encode(jd_text, convert_to_tensor=True)
    return util.cos_sim(emb1, emb2).item()

# ----------------------------
# SAVE DATA
# ----------------------------
def save_data(row):
    df = pd.DataFrame([row])
    if not os.path.exists(DATA_FILE):
        df.to_csv(DATA_FILE, index=False)
    else:
        df.to_csv(DATA_FILE, mode='a', header=False, index=False)

# ----------------------------
# SAFE DOWNLOAD
# ----------------------------
def download_resume(file_path):
    with open(file_path, "rb") as f:
        st.download_button(
            label="📥 Download Resume",
            data=f.read(),
            file_name=os.path.basename(file_path),
            mime="application/pdf"
        )

# ----------------------------
# SESSION STATE
# ----------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.role = None

# ----------------------------
# LOGOUT
# ----------------------------
def logout():
    st.session_state.logged_in = False
    st.session_state.role = None
    st.rerun()

# ----------------------------
# SIDEBAR LOGIN
# ----------------------------
st.sidebar.title("🔐 Login")

role = st.sidebar.selectbox("Login as", ["Candidate", "HR"])
password = st.sidebar.text_input("Password", type="password")

if st.sidebar.button("Login"):
    if role == "HR":
        if password == "admin123":
            st.session_state.logged_in = True
            st.session_state.role = "HR"
        else:
            st.sidebar.error("Wrong Password")
    else:
        st.session_state.logged_in = True
        st.session_state.role = "Candidate"

if st.session_state.logged_in:
    if st.sidebar.button("🚪 Logout"):
        logout()

# ----------------------------
# CANDIDATE PAGE
# ----------------------------
if st.session_state.logged_in and st.session_state.role == "Candidate":

    st.subheader("📄 Candidate Registration")

    name = st.text_input("👤 Name")
    email = st.text_input("📧 Email")
    phone = st.text_input("📱 Phone Number")
    address = st.text_area("📍 Location")

    resume = st.file_uploader("📎 Upload Resume (PDF)", type=["pdf"])

    if st.button("Submit"):
        if name and email and resume:

            file_path = f"resumes/{name}_{resume.name}"

            with open(file_path, "wb") as f:
                f.write(resume.getbuffer())

            save_data({
                "Name": name,
                "Email": email,
                "Phone": phone,
                "Location": address,
                "Resume": resume.name
            })

            st.success("✅ Submitted Successfully!")
        else:
            st.warning("Please fill all fields")

# ----------------------------
# HR PAGE
# ----------------------------
elif st.session_state.logged_in and st.session_state.role == "HR":

    st.subheader("👨‍💼 HR Dashboard")

    job_description = st.text_area("📌 Enter Job Description")

    threshold = 0.6

    if st.button("Analyze Candidates"):

        if not job_description.strip():
            st.warning("Please enter Job Description")

        elif not os.path.exists(DATA_FILE):
            st.warning("No candidates found!")

        else:
            df = pd.read_csv(DATA_FILE)
            scores = []

            with st.spinner("Analyzing resumes..."):
                for i in range(len(df)):

                    path = f"resumes/{df['Resume'][i]}"

                    if not os.path.exists(path):
                        scores.append(0)
                        continue

                    text = extract_text(path)

                    if text.strip() == "":
                        score = 0
                    else:
                        text_clean = preprocess(text)
                        jd_clean = preprocess(job_description)
                        score = calculate_score(text_clean, jd_clean)

                    scores.append(score)

            df["Score"] = scores
            df["Score (%)"] = (df["Score"] * 100).round(2)

            df = df.sort_values(by="Score", ascending=False)

            df["Status"] = df["Score"].apply(
                lambda x: "✅ Selected" if x >= threshold else "❌ Not Selected"
            )

            st.success("✅ Analysis Complete")

            st.subheader("🏆 Ranked Candidates")
            st.dataframe(df)

            st.subheader("🎯 Selected Candidates")
            selected_df = df[df["Status"] == "✅ Selected"]
            st.dataframe(selected_df)

            st.subheader("❌ Rejected Candidates")
            st.dataframe(df[df["Status"] == "❌ Not Selected"])

            # ----------------------------
            # SHOW + DOWNLOAD RESUMES
            # ----------------------------
            st.subheader("📂 Selected Resumes")

            if len(selected_df) == 0:
                st.warning("No selected candidates")
            else:
                for i in range(len(selected_df)):

                    name = selected_df.iloc[i]["Name"]
                    score = selected_df.iloc[i]["Score"]
                    file_path = f"resumes/{selected_df.iloc[i]['Resume']}"

                    with st.expander(f"👤 {name} (Score: {round(score*100,2)}%)"):

                        download_resume(file_path)

                        st.info("📌 Click download to view resume safely")

# ----------------------------
# DEFAULT
# ----------------------------
else:
    st.title("🔐 Please Login from Sidebar")
