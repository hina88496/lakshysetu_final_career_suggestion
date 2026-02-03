import streamlit as st
from datetime import datetime
import os
import pytz
import pickle
import numpy as np
import pandas as pd
import streamlit.components.v1 as components
from deep_translator import GoogleTranslator
translator = GoogleTranslator(source='auto', target='en')


# ----------------- IMPORT PREDICTION FUNCTIONS -----------------
# Ensure these files are in the same directory
try:
    from ssc import predict_stream
    from math_career import predict_math_career
    from bio import predict_biology_career
    from com import predict_commerce_career
    from arts import predict_arts_career
except ImportError:
    st.error("Prediction modules (ssc, math_career, etc.) not found. Please ensure .py files are present.")

# Page configuration
st.set_page_config(
    page_title="Career Guidance System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for futuristic UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Roboto:wght@300;400;500&display=swap');
    
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    }
    
    .main-container {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(0, 255, 255, 0.3);
        border-radius: 20px;
        padding: 30px;
        backdrop-filter: blur(10px);
        box-shadow: 0 0 30px rgba(0, 255, 255, 0.2);
        margin: 20px 0;
    }
    
    .datetime-display {
        font-family: 'Orbitron', monospace;
        color: #00ffff;
        font-size: 18px;
        text-shadow: 0 0 10px #00ffff;
        margin-bottom: 20px;
    }
    
    .title-text {
        font-family: 'Orbitron', monospace;
        color: #ffffff;
        text-align: center;
        font-size: 32px;
        text-shadow: 0 0 20px #00ffff;
        margin-bottom: 30px;
    }
    
    .class-btn-10 {
        background: linear-gradient(135deg, #1e88e5 0%, #1565c0 100%);
        color: white;
        padding: 20px 40px;
        border-radius: 15px;
        font-size: 24px;
        font-weight: bold;
        text-align: center;
        box-shadow: 0 5px 20px rgba(30, 136, 229, 0.5);
        border: 2px solid #42a5f5;
    }
    
    .class-btn-12 {
        background: linear-gradient(135deg, #43a047 0%, #2e7d32 100%);
        color: white;
        padding: 20px 40px;
        border-radius: 15px;
        font-size: 24px;
        font-weight: bold;
        text-align: center;
        box-shadow: 0 5px 20px rgba(67, 160, 71, 0.5);
        border: 2px solid #66bb6a;
    }
    
    .stream-badge {
        padding: 15px 25px;
        border-radius: 25px;
        color: white;
        font-weight: bold;
        text-align: center;
        margin: 5px;
        cursor: pointer;
    }
    
    .science-maths { background: linear-gradient(135deg, #1976d2 0%, #0d47a1 100%); }
    .science-bio { background: linear-gradient(135deg, #7b1fa2 0%, #4a148c 100%); }
    .commerce { background: linear-gradient(135deg, #f9a825 0%, #f57f17 100%); }
    .arts { background: linear-gradient(135deg, #e91e63 0%, #c2185b 100%); }
    
    .stButton > button {
        width: 100%;
        border-radius: 15px;
        padding: 15px 30px;
        font-size: 18px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 5px 20px rgba(0, 255, 255, 0.4);
    }
    
    .input-section {
        background: rgba(255, 255, 255, 0.08);
        border-radius: 15px;
        padding: 25px;
        margin: 15px 0;
        border: 1px solid rgba(0, 255, 255, 0.2);
    }
    
    .section-header {
        color: #00ffff;
        font-size: 20px;
        font-weight: bold;
        margin-bottom: 15px;
        text-shadow: 0 0 10px rgba(0, 255, 255, 0.5);
    }
    
    h1, h2, h3 {
        color: #ffffff !important;
    }
    
    .stSelectbox label, .stNumberInput label, .stSlider label {
        color: #e0e0e0 !important;
    }
    
    # -----------------------------
# SESSION STATE INIT
# -----------------------------
if 'selected_class' not in st.session_state: st.session_state.selected_class = None
if 'selected_stream' not in st.session_state: st.session_state.selected_stream = None
if 'language' not in st.session_state: st.session_state.language = 'English'
if 'chat_history' not in st.session_state: st.session_state.chat_history = []


</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'selected_class' not in st.session_state:
    st.session_state.selected_class = None
if 'selected_stream' not in st.session_state:
    st.session_state.selected_stream = None
if 'language' not in st.session_state:
    st.session_state.language = 'English'
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Language translations
translations = {
    'English': {
        'title': '🎓 Career Guidance System',
        'select_class': 'Select Your Class',
        'class_10': 'CLASS 10',
        'class_12': 'CLASS 12',
        'select_stream': 'Select Your Stream',
        'science_maths': 'Science (Maths)',
        'science_bio': 'Science (Biology)',
        'commerce': 'Commerce',
        'arts': 'Arts',
        'academic': 'Academic Performance',
        'skills': 'Skills & Abilities',
        'interests': 'Interests',
        'background': 'Background Information',
        'predict': 'Predict Career Path',
        'back': '← Back'
    },
    'हिंदी': {
        'title': '🎓 करियर मार्गदर्शन प्रणाली',
        'select_class': 'अपनी कक्षा चुनें',
        'class_10': 'कक्षा 10',
        'class_12': 'कक्षा 12',
        'select_stream': 'अपनी स्ट्रीम चुनें',
        'science_maths': 'विज्ञान (गणित)',
        'science_bio': 'विज्ञान (जीव विज्ञान)',
        'commerce': 'वाणिज्य',
        'arts': 'कला',
        'academic': 'शैक्षणिक प्रदर्शन',
        'skills': 'कौशल और क्षमताएं',
        'interests': 'रुचियां',
        'background': 'पृष्ठभूमि जानकारी',
        'predict': 'करियर पथ की भविष्यवाणी करें',
        'back': '← वापस'
    },
    'ગુજરાતી': {
        'title': '🎓 કારકિર્દી માર્ગદર્શન સિસ્ટમ',
        'select_class': 'તમારો વર્ગ પસંદ કરો',
        'class_10': 'વર્ગ 10',
        'class_12': 'વર્ગ 12',
        'select_stream': 'તમારી સ્ટ્રીમ પસંદ કરો',
        'science_maths': 'વિજ્ઞાન (ગણિત)',
        'science_bio': 'વિજ્ઞાન (જીવવિજ્ઞાન)',
        'commerce': 'વાણિજ્ય',
        'arts': 'કલા',
        'academic': 'શૈક્ષણિક પ્રદર્શન',
        'skills': 'કૌશલ્યો અને ક્ષમતાઓ',
        'interests': 'રસ',
        'background': 'પૃષ્ઠભૂમિ માહિતી',
        'predict': 'કારકિર્દી માર્ગની આગાહી કરો',
        'back': '← પાછા'
    }
}

def get_text(key):
    return translations[st.session_state.language].get(key, key)
def translate_dynamic(text):
    if st.session_state.language == "English":
        return text

    lang_map = {
        "हिंदी": "hi",
        "ગુજરાતી": "gu"
    }

    try:
        return GoogleTranslator(
            source="en",
            target=lang_map[st.session_state.language]
        ).translate(text)
    except Exception:
        return text


# Header with datetime and language selector
col1, col2, col3 = st.columns([2, 4, 2])

with col1:
    ist = pytz.timezone('Asia/Kolkata')
    current_time = datetime.now(ist)
    st.markdown(f"""
    <div class="datetime-display">
        {current_time.strftime('%A, %B %d, %Y')}<br>
        {current_time.strftime('%I:%M:%S %p IST')}
    </div>
    """, unsafe_allow_html=True)

with col3:
    language = st.selectbox(
        "🌐 Language",
        ['English', 'हिंदी', 'ગુજરાતી'],
        index=['English', 'हिंदी', 'ગુજરાતી'].index(st.session_state.language),
        key='lang_select'
    )
    st.session_state.language = language

# Title
st.markdown(f'<h1 class="title-text">{get_text("title")}</h1>', unsafe_allow_html=True)

# Main container
st.markdown('<div class="main-container">', unsafe_allow_html=True)

# Class Selection Screen
if st.session_state.selected_class is None:
    st.markdown(f'<h2 style="text-align: center; color: #00ffff;">{get_text("select_class")}</h2>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        subcol1, subcol2 = st.columns(2)
        
        with subcol1:
            st.markdown("""
            <div class="class-btn-10">
                <div style="font-size: 48px;">10</div>
                <div>CLASS 10</div>
            </div>
            """, unsafe_allow_html=True)
            if st.button(f"📚 {get_text('class_10')}", key="btn_10", use_container_width=True):
                st.session_state.selected_class = '10'
                st.rerun()
        
        with subcol2:
            st.markdown("""
            <div class="class-btn-12">
                <div style="font-size: 48px;">12</div>
                <div>CLASS 12</div>
            </div>
            """, unsafe_allow_html=True)
            if st.button(f"🎓 {get_text('class_12')}", key="btn_12", use_container_width=True):
                st.session_state.selected_class = '12'
                st.rerun()

# Stream Selection for Class 12
elif st.session_state.selected_class == '12' and st.session_state.selected_stream is None:
    if st.button(get_text('back')):
        st.session_state.selected_class = None
        st.rerun()
    
    st.markdown(f'<h2 style="text-align: center; color: #00ffff;">{get_text("select_stream")}</h2>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="stream-badge science-maths">🔢 Science<br>(Maths)</div>', unsafe_allow_html=True)
        if st.button(get_text('science_maths'), key="btn_maths"):
            st.session_state.selected_stream = 'maths'
            st.rerun()
    
    with col2:
        st.markdown('<div class="stream-badge science-bio">🧬 Science<br>(Biology)</div>', unsafe_allow_html=True)
        if st.button(get_text('science_bio'), key="btn_bio"):
            st.session_state.selected_stream = 'biology'
            st.rerun()
    
    with col3:
        st.markdown('<div class="stream-badge commerce">📊 Commerce</div>', unsafe_allow_html=True)
        if st.button(get_text('commerce'), key="btn_commerce"):
            st.session_state.selected_stream = 'commerce'
            st.rerun()
    
    with col4:
        st.markdown('<div class="stream-badge arts">🎨 Arts</div>', unsafe_allow_html=True)
        if st.button(get_text('arts'), key="btn_arts"):
            st.session_state.selected_stream = 'arts'
            st.rerun()


# ======================
# CLASS 10 PREDICTION UI
# ======================

elif st.session_state.selected_class == '10':

    if st.button("⬅ Back"):
        st.session_state.selected_class = None
        st.rerun()

    st.markdown(
        '<h2 style="text-align:center; color:#00ffff;">📚 Class 10 - Career Prediction</h2>',
        unsafe_allow_html=True
    )

    with st.form("class_10_form"):

        # ---------- Academic ----------
        st.markdown("### 📊 Academic Performance")
        col1, col2, col3 = st.columns(3)

        with col1:
            ssc_percentage = st.number_input("SSC Percentage", 0.0, 100.0, 75.0)
            maths_marks = st.number_input("Maths Marks", 0, 100, 75)

        with col2:
            science_marks = st.number_input("Science Marks", 0, 100, 75)
            english_marks = st.number_input("English Marks", 0, 100, 75)

        with col3:
            social_science_marks = st.number_input("Social Science Marks", 0, 100, 75)

        # ---------- Skills ----------
        st.markdown("### 🧠 Skills")
        col1, col2 = st.columns(2)

        with col1:
            logical_reasoning = st.slider("Logical Reasoning", 1, 10, 5)

        with col2:
            study_hours = st.slider("Study Hours Per Day", 0, 12, 2)

        # ---------- Interests ----------
        st.markdown("### 💡 Interests")
        col1, col2, col3 = st.columns(3)

        with col1:
            interest_science = st.slider("Interest in Science", 1, 10, 1)

        with col2:
            interest_commerce = st.slider("Interest in Commerce", 1, 10, 1)

        with col3:
            interest_arts = st.slider("Interest in Arts", 1, 10, 1)

        # ---------- Background ----------
        st.markdown("### 🏠 Background")
        col1, col2 = st.columns(2)

        with col1:
            family_background = st.selectbox(
                "Family Background",
                ["Business", "Service", "Professional", "Agriculture", "Other"]
            )
            school_type = st.selectbox(
                "School Type",
                ["Government", "Private", "Semi-Private", "International"]
            )

        with col2:
            location = st.selectbox(
                "Location",
                ["Urban", "Semi-Urban", "Rural"]
            )

        submitted = st.form_submit_button("🔮 Predict Stream", use_container_width=True)

    # ======================
    # PREDICTION LOGIC
    # ======================
    if submitted:

        # ✅ Create DataFrame (NO manual encoding)
        input_df = pd.DataFrame([{
            "SSC_Percentage": ssc_percentage,
            "Maths_Marks": maths_marks,
            "Science_Marks": science_marks,
            "English_Marks": english_marks,
            "SocialScience_Marks": social_science_marks,
            "Logical_Reasoning": logical_reasoning,
            "Interest_Science": interest_science,
            "Interest_Commerce": interest_commerce,
            "Interest_Arts": interest_arts,
            "Study_Hours_Per_Day": study_hours,
            "Family_Background": family_background,
            "School_Type": school_type,
            "Location": location
        }])

        result = predict_stream(input_df)
        st.success(f"🎯 Recommended Stream: **{result}**")        
        st.balloons()
        
        st.markdown(
            "<h3 style='color:white;'>🤖 Why this career?</h3>",
            unsafe_allow_html=True
        )
        reasons = []

        if maths_marks >= 70:
            reasons.append("Good mathematics foundation")

        if interest_science >= max(interest_commerce, interest_arts):
            reasons.append("Higher interest in Science")
            
        elif interest_commerce >= max(interest_science, interest_arts):
            reasons.append("Higher interest in Commerce")
        
        elif interest_arts >= max(interest_science, interest_commerce):
            reasons.append("Higher interest in Arts")
            
        if logical_reasoning >= 6:
            reasons.append("Strong logical reasoning")

        for r in reasons:
            st.markdown(
                f"""
                <div style="
                    background-color: rgba(255,255,255,0.08);
                    padding: 10px 14px;
                    border-radius: 10px;
                    color: white;
                    font-size: 17px;
                    margin-bottom: 8px;
                    box-shadow: 0 0 6px rgba(0,0,0,0.3);
                ">
                    ✔ {translate_dynamic(r)}
                </div>
                """,
                unsafe_allow_html=True
            )

# # ======================
# CLASS 12 MATHS PREDICTION
# ======================
elif st.session_state.selected_class == '12' and st.session_state.selected_stream == 'maths':

    if st.button("⬅ Back"):
        st.session_state.selected_class = None
        st.rerun()

    st.markdown(
        '<h2 style="text-align:center; color:#00ffff;">🔢 Class 12 Science (Maths) - Career Prediction</h2>',
        unsafe_allow_html=True
    )

    with st.form("class_12_maths_form"):

        # ---------- Academic ----------
        st.markdown("### 📊 Academic Performance")
        col1, col2, col3 = st.columns(3)

        with col1:
            hsc_percentage = st.number_input("HSC Percentage", 0.0, 100.0, 75.0)
            maths_marks = st.number_input("Maths Marks", 0, 100, 75)

        with col2:
            physics_marks = st.number_input("Physics Marks", 0, 100, 75)
            chemistry_marks = st.number_input("Chemistry Marks", 0, 100, 75)

        with col3:
            english_marks = st.number_input("English Marks", 0, 100, 75)

        # ---------- Skills ----------
        st.markdown("### 🧠 Skills")
        col1, col2, col3 = st.columns(3)

        with col1:
            logical_reasoning = st.slider("Logical Reasoning", 1, 10, 5)

        with col2:
            problem_solving = st.slider("Problem Solving Skills", 1, 10, 5)

        with col3:
            analytical_thinking = st.slider("Analytical Thinking", 1, 10, 5)

        # ---------- Interests ----------
        st.markdown("### 💡 Interests")
        col1, col2, col3 = st.columns(3)

        with col1:
            coding_interest = st.slider("Interest in Coding", 1, 10, 1)

        with col2:
            machine_interest = st.slider("Interest in Machines", 1, 10, 1)

        with col3:
            creativity_level = st.slider("Creativity Level", 1, 10, 1)

        # ---------- Background ----------
        st.markdown("### 🏠 Background")
        col1, col2 = st.columns(2)

        with col1:
            location = st.selectbox(
                "Location",
                ["Urban", "Semi-Urban", "Rural"]
            )

        with col2:
            entrance_exam_score = st.number_input("Entrance Exam Score", 0, 100, 75)

        submitted = st.form_submit_button("🔮 Predict Career", use_container_width=True)

    # ======================
    # PREDICTION LOGIC
    # ======================
    if submitted:

        input_df = pd.DataFrame([{
            "HSC_Percentage": hsc_percentage,
            "Maths_Marks": maths_marks,
            "Physics_Marks": physics_marks,
            "Chemistry_Marks": chemistry_marks,
            "English_Marks": english_marks,
            "Logical_Reasoning": logical_reasoning,
            "Problem_Solving_Skills": problem_solving,
            "Analytical_Thinking": analytical_thinking,
            "Coding_Interest": coding_interest,
            "Machine_Interest": machine_interest,
            "Creativity_Level": creativity_level,
            "Entrance_Exam_Score": entrance_exam_score,
            "Location": location
        }])

        result = predict_math_career(input_df)

        st.success(f"🎯 Recommended Career: **{result}**")
        st.balloons()

        # ---------- WHY THIS CAREER ----------
        st.markdown(
            "<h3 style='color:white;'>🤖 Why this career?</h3>",
            unsafe_allow_html=True
        )

        reasons = []

        if maths_marks >= 70:
            reasons.append("Strong mathematics foundation")

        if physics_marks >= 65:
            reasons.append("Good understanding of Physics")

        if logical_reasoning >= 6:
            reasons.append("Strong logical reasoning ability")

        if problem_solving >= 6:
            reasons.append("Good problem-solving skills")

        if coding_interest >= max(machine_interest, creativity_level):
            reasons.append("Higher interest in Coding and Software field")

        elif machine_interest >= max(coding_interest, creativity_level):
            reasons.append("Higher interest in Machines and Engineering field")

        elif creativity_level >= max(coding_interest, machine_interest):
            reasons.append("Creative mindset suitable for innovative careers")

        if entrance_exam_score >= 70:
            reasons.append("Good entrance exam preparation")

        if not reasons:
            reasons.append("Balanced academic performance and skill set")

        for r in reasons:
            st.markdown(
                f"""
                <div style="
                    background-color: rgba(255,255,255,0.08);
                    padding: 10px 14px;
                    border-radius: 10px;
                    color: white;
                    font-size: 17px;
                    margin-bottom: 8px;
                    box-shadow: 0 0 6px rgba(0,0,0,0.3);
                ">
                    ✔ {translate_dynamic(r)}
                </div>
                """,
                unsafe_allow_html=True
            )

# Input Form for Class 12 - Biology
elif st.session_state.selected_class == '12' and st.session_state.selected_stream == 'biology':

    if st.button(get_text('back')):
        st.session_state.selected_stream = None
        st.rerun()

    st.markdown(
        '<h2 style="text-align: center; color: #00ffff;">🧬 Class 12 Science (Biology) - Career Prediction</h2>',
        unsafe_allow_html=True
    )

    with st.form("class_12_bio_form"):

        # ================= Academic =================
        st.markdown('<div class="section-header">📊 Academic Performance</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)

        with col1:
            hsc_percentage = st.number_input("HSC Percentage", 0.0, 100.0, 75.0)
            biology_marks = st.number_input("Biology Marks", 0, 100, 75)

        with col2:
            chemistry_marks = st.number_input("Chemistry Marks", 0, 100, 75)
            physics_marks = st.number_input("Physics Marks", 0, 100, 75)

        with col3:
            english_marks = st.number_input("English Marks", 0, 100, 75)

        st.markdown("---")

        # ================= Skills =================
        st.markdown('<div class="section-header">🧠 Skills</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)

        with col1:
            logical_reasoning = st.slider("Logical Reasoning", 1, 10, 5)
            study_hours = st.slider("Study Hours Per Day", 1, 12, 5)

        with col2:
            interest_biology = st.slider("Interest in Biology", 1, 10, 5)
            interest_chemistry = st.slider("Interest in Chemistry", 1, 10, 5)

        st.markdown("---")

        # ================= Other Factors =================
        st.markdown('<div class="section-header">📝 Other Factors</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)

        with col1:
            interest_medicine = st.slider("Interest in Medicine", 1, 10, 5)

        with col2:
            interest_arts = st.slider("Interest in Arts", 1, 10, 3)

        with col3:
            
            school_type = st.selectbox(
                "School Type",
                ["Government", "Private"]
            )
            location = st.selectbox(
                "Location",
                ["Urban", "Semi-Urban", "Rural"]
            )

        submitted = st.form_submit_button("🔮 Predict Career", use_container_width=True)

    # ================= Prediction =================
    if submitted:

        input_df = pd.DataFrame([{
            "HSC_Percentage": hsc_percentage,
            "Biology_Marks": biology_marks,
            "Chemistry_Marks": chemistry_marks,
            "Physics_Marks": physics_marks,
            "English_Marks": english_marks,
            "Logical_Reasoning": logical_reasoning,
            "Study_Hours_Per_Day": study_hours,
            "Interest_Biology": interest_biology,
            "Interest_Chemistry": interest_chemistry,
            "Interest_Medicine": interest_medicine,
            "Interest_Arts": interest_arts,
            "School_Type": school_type,
            "Location": location
        }])

        result = predict_biology_career(input_df)
        st.success(f"🎯 Recommended Career: **{result}**")
        st.balloons()
        st.markdown(
            "<h3 style='color:white;'>🤖 Why this career?</h3>",
            unsafe_allow_html=True
        )
        reasons = []

        if biology_marks >= 70:
            reasons.append("Strong performance in Biology")

        if interest_biology >= 6:
            reasons.append("High interest in biological sciences")

        if interest_medicine >= 6:
            reasons.append("Strong inclination towards medical and healthcare fields")

        if study_hours >= 5:
            reasons.append("Consistent study habits")

        if logical_reasoning >= 6:
            reasons.append("Good analytical and logical thinking")

        if not reasons:
            reasons.append("Balanced academic profile suitable for biology-based careers")

        for r in reasons:
            st.markdown(
                f"""
                <div style="
                    background-color: rgba(255,255,255,0.08);
                    padding: 10px 14px;
                    border-radius: 10px;
                    color: white;
                    font-size: 17px;
                    margin-bottom: 8px;
                    box-shadow: 0 0 6px rgba(0,0,0,0.3);
                ">
                    ✔ {translate_dynamic(r)}
                </div>
                """,
                unsafe_allow_html=True
            )

# Input Form for Class 12 - Commerce

elif st.session_state.selected_class == '12' and st.session_state.selected_stream == 'commerce':
    if st.button(get_text('back')):
        st.session_state.selected_stream = None
        st.rerun()
    
    st.markdown('<h2 style="text-align: center; color: #00ffff;">📊 Class 12 Commerce - Career Prediction</h2>', unsafe_allow_html=True)
    
    with st.form("class_12_commerce_form"):
        # Academic Performance
        st.markdown(f'<div class="section-header">📊 {get_text("academic")}</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        with col1:
            hsc_percentage = st.number_input("HSC Percentage", min_value=0.0, max_value=100.0, value=75.0, step=0.1)
            maths_marks = st.number_input("Maths Marks", min_value=0, max_value=100, value=75)
        with col2:
            accounts_marks = st.number_input("Accounts Marks", min_value=0, max_value=100, value=75)
            economics_marks = st.number_input("Economics Marks", min_value=0, max_value=100, value=75)
        with col3:
            business_studies_marks = st.number_input("Business Studies Marks", min_value=0, max_value=100, value=75)
            english_marks = st.number_input("English Marks", min_value=0, max_value=100, value=75)
        
        st.markdown("---")
        
        # Skills
        st.markdown(f'<div class="section-header">🧠 {get_text("skills")}</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            logical_reasoning = st.slider("Logical Reasoning", 1, 10, 5)
            interest_level = st.slider("Interest Level", 1, 10, 5)
        with col2:
            risk_taking_ability = st.slider("Risk Taking Ability", 1, 10, 5)
            communication_skills = st.slider("Communication Skills", 1, 10, 5)
        
        st.markdown("---")
        
        # Other Factors
        st.markdown(f'<div class="section-header">📝 Other Factors</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            entrance_exam_score = st.number_input("Entrance Exam Score", min_value=0, max_value=100, value=75)
            
        with col2:
            location = st.selectbox("Location", ["Urban", "Semi-Urban", "Rural"])
        
        submitted = st.form_submit_button(f"🔮 {get_text('predict')}", use_container_width=True)
        
    if submitted:

        input_df = pd.DataFrame([{
    "HSC_Percentage": hsc_percentage,
    "Maths_Marks": maths_marks,
    "Accounts_Marks": accounts_marks,
    "Economics_Marks": economics_marks,
    "Business_Studies_Marks": business_studies_marks,
    "English_Marks": english_marks,
    "Logical_Reasoning": logical_reasoning,
    "Interest_Level": interest_level,
    "Risk_Taking_Ability": risk_taking_ability,
    "Communication_Skills": communication_skills,
    "Entrance_Exam_Score": entrance_exam_score,
    "Location": location   # STRING, not index
}])

        result = predict_commerce_career(input_df)
        st.success(f"🎯 Recommended Career: **{result}**")
        st.balloons()
        st.markdown(
            "<h3 style='color:white;'>🤖 Why this career?</h3>",
            unsafe_allow_html=True
        )
        reasons = []

        if accounts_marks >= 70:
            reasons.append("Strong understanding of Accounts")

        if economics_marks >= 65:
            reasons.append("Good grasp of Economics concepts")

        if communication_skills >= 6:
            reasons.append("Effective communication and presentation skills")

        if risk_taking_ability >= 6:
            reasons.append("Good risk-taking and decision-making ability")

        if interest_level >= 6:
            reasons.append("High interest in business and commerce-related fields")

        if not reasons:
            reasons.append("Overall aptitude suitable for commerce-oriented careers")

        for r in reasons:
            st.markdown(
                f"""
                <div style="
                    background-color: rgba(255,255,255,0.08);
                    padding: 10px 14px;
                    border-radius: 10px;
                    color: white;
                    font-size: 17px;
                    margin-bottom: 8px;
                    box-shadow: 0 0 6px rgba(0,0,0,0.3);
                ">
                    ✔ {translate_dynamic(r)}
                </div>
                """,
                unsafe_allow_html=True
            )


            
# Input Form for Class 12 - Arts
elif st.session_state.selected_class == '12' and st.session_state.selected_stream == 'arts':
    if st.button(get_text('back')):
        st.session_state.selected_stream = None
        st.rerun()
    
    st.markdown('<h2 style="text-align: center; color: #00ffff;">🎨 Class 12 Arts - Career Prediction</h2>', unsafe_allow_html=True)
    
    with st.form("class_12_arts_form"):
        # Academic Performance
        st.markdown(f'<div class="section-header">📊 {get_text("academic")}</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        with col1:
            hsc_percentage = st.number_input("HSC Percentage", min_value=0.0, max_value=100.0, value=75.0, step=0.1)
            english_marks = st.number_input("English Marks", min_value=0, max_value=100, value=75)
        with col2:
            history_marks = st.number_input("History Marks", min_value=0, max_value=100, value=75)
            geography_marks = st.number_input("Geography Marks", min_value=0, max_value=100, value=75)
        with col3:
            political_science_marks = st.number_input("Political Science Marks", min_value=0, max_value=100, value=75)
            sociology_marks = st.number_input("Sociology Marks", min_value=0, max_value=100, value=75)
        
        st.markdown("---")
        
        # Skills
        st.markdown(f'<div class="section-header">🧠 {get_text("skills")}</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            creativity_level = st.slider("Creativity Level", 1, 10, 5)
            communication_skills = st.slider("Communication Skills", 1, 10, 5)
            critical_thinking = st.slider("Critical Thinking", 1, 10, 5)
        with col2:
            empathy_level = st.slider("Empathy Level", 1, 10, 5)
            interest_level = st.slider("Interest Level", 1, 10, 5)
        
        st.markdown("---")
        
        # Other Factors
        st.markdown(f'<div class="section-header">📝 Other Factors</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            entrance_exam_score = st.number_input("Entrance Exam Score", min_value=0, max_value=100, value=75)
        with col2:
            location = st.selectbox("Location", ["Urban", "Semi-Urban", "Rural"])
        
        submitted = st.form_submit_button(f"🔮 {get_text('predict')}", use_container_width=True)
        
    if submitted:

        input_df = pd.DataFrame([{
    "HSC_Percentage": hsc_percentage,
    "English_Marks": english_marks,
    "History_Marks": history_marks,
    "Geography_Marks": geography_marks,
    "Political_Science_Marks": political_science_marks,
    "Sociology_Marks": sociology_marks,
    "Creativity_Level": creativity_level,
    "Communication_Skills": communication_skills,
    "Critical_Thinking": critical_thinking,
    "Empathy_Level": empathy_level,
    "Interest_Level": interest_level,
    "Entrance_Exam_Score": entrance_exam_score,   # STRING
    "Location": location                      # STRING
}])

        result = predict_arts_career(input_df)

        st.success(f"🎯 Recommended Career: **{result}**")
        st.balloons()
        st.markdown(
            "<h3 style='color:white;'>🤖 Why this career?</h3>",
            unsafe_allow_html=True
        )
        reasons = []

        if creativity_level >= 6:
            reasons.append("High creativity and imagination")

        if communication_skills >= 6:
            reasons.append("Strong communication and expression skills")

        if empathy_level >= 6:
            reasons.append("High empathy and people understanding ability")

        if critical_thinking >= 6:
            reasons.append("Good critical and analytical thinking")

        if interest_level >= 6:
            reasons.append("Strong interest in arts and humanities")

        if not reasons:
            reasons.append("Well-rounded personality suitable for arts-related careers")

        for r in reasons:
            st.markdown(
                f"""
                <div style="
                    background-color: rgba(255,255,255,0.08);
                    padding: 10px 14px;
                    border-radius: 10px;
                    color: white;
                    font-size: 17px;
                    margin-bottom: 8px;
                    box-shadow: 0 0 6px rgba(0,0,0,0.3);
                ">
                    ✔ {translate_dynamic(r)}
                </div>
                """,
                unsafe_allow_html=True
            )


st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("<h2 style='color:#00ffff; text-align:center;'>💬 Chatbot Support</h2>", unsafe_allow_html=True)

import streamlit.components.v1 as components

# Is pure block ko copy karein
components.html("""
    <div id="bp-web-widget"></div>
    <script src="https://cdn.botpress.cloud/webchat/v3.5/inject.js"></script>
    
    <script>
      window.onload = function() {
        const script = document.createElement('script');
        script.src = "https://files.bpcontent.cloud/2026/01/31/14/20260131145148-ET4PFZ90.js";
        script.async = true;
        document.body.appendChild(script);
      };
    </script>
""", height=600)


# -----------------------------
# 5. FOOTER
# -----------------------------
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("<div style='text-align:center; color:#888;'>🎓 Career Guidance AI | Futuristic UI Edition</div>", unsafe_allow_html=True)

