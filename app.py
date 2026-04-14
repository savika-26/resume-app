import streamlit as st
import pandas as pd
import os
import base64
import pdfplumber
from sentence_transformers import SentenceTransformer, util
import nltk
from nltk.corpus import stopwords
import string

# ----------------------------
# SETUP
# ----------------------------
st.set_page_config(page_title="Resume Screening App", layout="wide")

# TITLE + IMAGE
st.title("📄 AI Resume Screening System")
st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=120)
st.caption("Smart Candidate Screening using AI")

if not os.path.exists("resumes"):
    os.makedirs("resumes")

DATA_FILE = "data.csv"

# ----------------------------
# MODEL
# ----------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# ----------------------------
# NLTK
# ----------------------------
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
# EXTRACT PDF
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
# SCORE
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
# SHOW PDF
# ----------------------------
def show_pdf(file_path):
    with open(file_path, "rb") as f:
        base64_pdf = base64.b64encode(f.read()).decode("utf-8")

    st.markdown(f"""
    <iframe src="data:application/pdf;base64,{base64_pdf}" 
    width="700" height="900"></iframe>
    """, unsafe_allow_html=True)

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

# LOGOUT BUTTON
if st.session_state.logged_in:
    if st.sidebar.button("🚪 Logout"):
        logout()

# ----------------------------
# CANDIDATE SECTION
# ----------------------------
if st.session_state.logged_in and st.session_state.role == "Candidate":

    st.title("📄 Candidate Registration")

    name = st.text_input("👤 Name")
    email = st.text_input("📧 Email")
    phone = st.text_input("📱 Phone Number")
    address = st.text_area("📍 Location")

    resume = st.file_uploader("📎 Upload Resume (PDF)", type=["pdf"])

    if st.button("Submit"):
        if name and email and resume:

            file_path = f"resumes/{resume.name}"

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
# HR SECTION
# ----------------------------
elif st.session_state.logged_in and st.session_state.role == "HR":

    st.title("👨‍💼 HR Dashboard")

    # HR ENTERS JD (NOW FIXED AS YOU WANTED)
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
                        jd_clean = job_description.lower().strip()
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
            st.dataframe(df[df["Status"] == "✅ Selected"])

            st.subheader("❌ Rejected Candidates")
            st.dataframe(df[df["Status"] == "❌ Not Selected"])

            st.subheader("📂 Selected Resumes")

            selected_df = df[df["Status"] == "✅ Selected"]

            if len(selected_df) == 0:
                st.warning("No selected candidates")
            else:
                for i in range(len(selected_df)):
                    name = selected_df.iloc[i]["Name"]
                    score = selected_df.iloc[i]["Score"]
                    file_path = f"resumes/{selected_df.iloc[i]['Resume']}"

                    with st.expander(f"👤 {name} (Score: {round(score*100,2)}%)"):
                        show_pdf(file_path)

# ----------------------------
# DEFAULT
# ----------------------------
else:
    st.title("🔐 Please Login from Sidebar")