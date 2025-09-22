import streamlit as st
import mysql.connector
import pandas as pd
import joblib
import requests
import os
import warnings
from pathlib import Path
import numpy as np
from datetime import date, timedelta
from sklearn.ensemble import RandomForestRegressor
import plotly.graph_objects as go

warnings.filterwarnings("ignore", category=UserWarning)

DB_HOST = "localhost"
DB_USER = "root"
DB_PASS = "root"
DB_NAME = "smartfarm_db"

OWM_KEY = "your_openweather_api_key" 

MODEL_DIR = Path("models")
MODEL_FILE = MODEL_DIR / "rf_model.joblib"

LANGUAGES = {
    "English": "en",
    "తెలుగు (Telugu)": "te",
    "தமிழ் (Tamil)": "ta",
    "हिंदी (Hindi)": "hi",
    "ಕನ್ನಡ (Kannada)": "kn",
    "മലയാളം (Malayalam)": "ml",
}

TRANSLATIONS = {
    "login_title": {
        "en": "🌾 Smart Farming Login",
        "te": "🌾 స్మార్ట్ ఫార్మింగ్ లాగిన్",
        "ta": "🌾 ஸ்மார்ட் விவசாய உள்நுழைவு",
        "hi": "🌾 स्मार्ट फार्मिंग लॉगिन",
        "kn": "🌾 ಸ್ಮಾರ್ಟ್ ಫಾರ್ಮಿಂಗ್ ಲಾಗಿನ್",
        "ml": "🌾 സ്മാർട്ട് ഫാമിംഗ് ലോഗിൻ"
    },
    "username": {
        "en": "Username",
        "te": "వాడుకరి పేరు",
        "ta": "பயனர் பெயர்",
        "hi": "उपयोगकर्ता नाम",
        "kn": "ಬಳಕೆದಾರ ಹೆಸರು",
        "ml": "ഉപയോക്തൃനാമം"
    },
    "password": {
        "en": "Password",
        "te": "పాస్వర్డ్",
        "ta": "கடவுச்சொல்",
        "hi": "पासवर्ड",
        "kn": "ಗುಪ್ತಪದ",
        "ml": "പാസ്‌വേഡ്"
    },
    "login": {
        "en": "Login",
        "te": "లాగిన్",
        "ta": "உள்நுழை",
        "hi": "लॉग इन",
        "kn": "ಲಾಗಿನ್",
        "ml": "ലോഗിൻ"
    },
    "select_crop": {
        "en": "Select Crop",
        "te": "పంట ఎంచుకోండి",
        "ta": "பயிரை தேர்வு செய்க",
        "hi": "फसल चुनें",
        "kn": "ಬೆಳೆ ಆಯ್ಕೆಮಾಡಿ",
        "ml": "വിള തിരഞ്ഞെടുക്കുക"
    },
    "select_district": {
        "en": "Select District",
        "te": "జిల్లాను ఎంచుకోండి",
        "ta": "மாவட்டத்தை தேர்வு செய்க",
        "hi": "जिला चुनें",
        "kn": "ಜಿಲ್ಲೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ",
        "ml": "ജില്ല തിരഞ്ഞെടുക്കുക"
    },
    "soil_type": {
        "en": "Soil Type",
        "te": "మట్టి రకం",
        "ta": "மண் வகை",
        "hi": "मिट्टी का प्रकार",
        "kn": "ಮಣ್ಣಿನ ಪ್ರಕಾರ",
        "ml": "മണ്ണിന്റെ തരം"
    },
    "planting_date": {
        "en": "Planting Date",
        "te": "నాటే తేదీ",
        "ta": "நடவு தேதி",
        "hi": "रोपण की तारीख",
        "kn": "ನೆಡುವ ದಿನಾಂಕ",
        "ml": "നട്ട് തീയതി"
    },
    "area": {
        "en": "Area (hectares)",
        "te": "విస్తీర్ణం (హెక్టార్లు)",
        "ta": "பரப்பு (ஹெக்டேர்)",
        "hi": "क्षेत्रफल (हेक्टेयर)",
        "kn": "ಪ್ರದೇಶ (ಹೆಕ್ಟೇರ್)",
        "ml": "പ്രദേശം (ഹെക്ടർ)"
    },
    "predict": {
        "en": "Predict Yield",
        "te": "ఫలితాన్ని అంచనా వేయండి",
        "ta": "விளைச்சலை கணிக்கவும்",
        "hi": "उपज का पूर्वानुमान करें",
        "kn": "ಬೆಳೆ ಪೂರ್ವಾನುಮಾನ",
        "ml": "വിള പ്രവചിക്കുക"
    },
    "prediction_result": {
        "en": "Prediction Result",
        "te": "అంచనా ఫలితం",
        "ta": "முன்கணிப்பு முடிவு",
        "hi": "अनुमानित परिणाम",
        "kn": "ಅಂದಾಜು ಫಲಿತಾಂಶ",
        "ml": "പ്രവചന ഫലം"
    },
    "total_yield": {
        "en": "Total Yield",
        "te": "మొత్తం ఫలితం"
    },
    "yield_per_ha": {
        "en": "Yield per hectare",
        "te": "ప్రతి హెక్టరుకు ఫలితం"
    },
    "rainfall": {
        "en": "Rainfall",
        "te": "వర్షపాతం"
    },
    "avg_temp": {
        "en": "Average Temp",
        "te": "సగటు ఉష్ణోగ్రత"
    },
    "suggestion": {
        "en": "Suggestion",
        "te": "సూచన"
    }
}

def t(key, lang="en"):
    return TRANSLATIONS.get(key, {}).get(lang, key)

# =====================
# DB Helpers
# =====================
def get_conn():
    return mysql.connector.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASS,
        database=DB_NAME
    )

def check_user(username, password):
    try:
        conn = get_conn()
        cur = conn.cursor()
        cur.execute(
            "SELECT id FROM users WHERE username=%s AND password_hash=SHA2(%s,256)",
            (username, password)
        )
        row = cur.fetchone()
        conn.close()
        return row is not None
    except Exception as e:
        st.error(f"DB error: {e}")
        return False

def fetch_districts_from_db():
    try:
        conn = get_conn()
        df = pd.read_sql(
            "SELECT d.id, d.name, d.state, s.soil_type, d.lat, d.lon "
            "FROM districts d LEFT JOIN soil_types s ON d.id=s.district_id ORDER BY d.name",
            con=conn
        )
        conn.close()
        return df.to_dict(orient="records")
    except:
        return []

def fetch_crops_from_db():
    try:
        conn = get_conn()
        df = pd.read_sql(
            "SELECT id, name, default_growth_days, expected_yield_per_hectare FROM crops ORDER BY name",
            con=conn
        )
        conn.close()
        return df.to_dict(orient="records")
    except:
        return []

# =====================
# Weather & Model
# =====================
def fetch_monthly_avg_from_db(district_id: int, month: int):
    # Placeholder: replace with real DB values
    return {"avg_rainfall_mm": 100.0, "avg_temp_c": 28.0}

def aggregate_weather_for_period(district_row: dict, start_date: date, end_date: date):
    days = (end_date - start_date).days + 1
    total_rain = 0
    temps = []
    for i in range(days):
        current_date = start_date + timedelta(days=i)
        avg = fetch_monthly_avg_from_db(district_row["id"], current_date.month)
        total_rain += avg["avg_rainfall_mm"] / 30
        temps.append(avg["avg_temp_c"])
    return {"total_rain_mm": round(total_rain,2), "avg_temp_c": round(np.mean(temps),2)}

def train_model_from_db():
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump({"model": model}, MODEL_FILE)
    return model

def load_model_or_train():
    if MODEL_FILE.exists():
        obj = joblib.load(MODEL_FILE)
        return obj.get("model")
    else:
        return train_model_from_db()

def predict_yield(district_id, crop_id, planting_date, area):
    try:
        conn = get_conn()
        crop_df = pd.read_sql("SELECT * FROM crops WHERE id=%s", conn, params=(crop_id,))
        dist_df = pd.read_sql("SELECT * FROM districts WHERE id=%s", conn, params=(district_id,))
        conn.close()
    except Exception as e:
        st.warning(f"DB fetch failed: {e}")
        return {"total_yield":0,"yield_per_hectare":0,"rainfall":0,"temperature":0,"suggestion":"DB error"}

    growth_days = int(crop_df.loc[0,"default_growth_days"])
    expected_yield = float(crop_df.loc[0,"expected_yield_per_hectare"])
    end_date = planting_date + timedelta(days=growth_days)
    weather = aggregate_weather_for_period(dist_df.loc[0], planting_date, end_date)

    X = pd.DataFrame([{
        "district_id": district_id,
        "crop_id": crop_id,
        "area_hectares": area,
        "avg_rainfall": weather["total_rain_mm"],
        "avg_temp": weather["avg_temp_c"]
    }])

    model = load_model_or_train()
    try:
        pred_total = model.predict(X)[0] if model else area*expected_yield
    except:
        pred_total = area*expected_yield

    yield_per_ha = pred_total/area
    suggestion = "✅ Good to harvest" if yield_per_ha>=expected_yield else "⚠️ Risk: Below expected"

    return {"total_yield":round(pred_total,2),
            "yield_per_hectare":round(yield_per_ha,2),
            "rainfall":round(weather["total_rain_mm"],2),
            "temperature":round(weather["avg_temp_c"],2),
            "suggestion":suggestion}

# =====================
# UI
# =====================
def login_page():
    st.title(t("login_title"))
    lang_choice = st.selectbox("🌐 Language", list(LANGUAGES.keys()))
    st.session_state["lang"] = LANGUAGES[lang_choice]

    username = st.text_input(t("username", st.session_state["lang"]))
    password = st.text_input(t("password", st.session_state["lang"]), type="password")
    if st.button(t("login", st.session_state["lang"])):
        if check_user(username, password):
            st.session_state["user"] = username
            st.success(f"✅ {username} logged in")
        else:
            st.error("❌ Invalid credentials")

def dashboard():
    lang = st.session_state.get("lang","en")
    districts = fetch_districts_from_db()
    crops = fetch_crops_from_db()
    dist_map = {f"{d['name']} ({d['state']})":d for d in districts}
    crop_map = {c["name"]:c for c in crops}

    st.title("🌱 Smart Farming Dashboard")
    crop_name = st.selectbox(t("select_crop",lang), list(crop_map.keys()))
    dist_name = st.selectbox(t("select_district",lang), list(dist_map.keys()))
    crop = crop_map[crop_name]
    district = dist_map[dist_name]

    st.write(f"**{t('soil_type',lang)}:** {district.get('soil_type','Unknown')}")
    planting_date = st.date_input(t("planting_date",lang), date.today())
    area = st.number_input(t("area",lang), min_value=0.01, value=1.0, format="%.2f")

    if st.button(t("predict",lang)):
        prediction = predict_yield(district["id"], crop["id"], planting_date, area)
        st.header(t("prediction_result",lang))
        st.metric(t("total_yield",lang), prediction['total_yield'])
        st.metric(t("yield_per_ha",lang), prediction['yield_per_hectare'])
        st.write(f"🌧️ {t('rainfall',lang)}: **{prediction['rainfall']} mm**")
        st.write(f"🌡️ {t('avg_temp',lang)}: **{prediction['temperature']} °C**")
        st.success(f"{t('suggestion',lang)}: {prediction['suggestion']}")

        # Plot rainfall
        growth_days = int(crop.get("default_growth_days",90))
        end_date = planting_date + timedelta(days=growth_days)
        days = (end_date-planting_date).days+1
        per_day_rain = [round(prediction['rainfall']/days,2)]*days
        dates = [planting_date+timedelta(days=i) for i in range(days)]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=dates,y=per_day_rain,name="Rainfall/day (approx)"))
        fig.update_layout(title_text="Estimated rainfall during crop growth",
                          xaxis_title="Date",yaxis_title="Rainfall (mm)")
        st.plotly_chart(fig,use_container_width=True)

# =====================
# MAIN
# =====================
def main():
    st.set_page_config(page_title="Smart Farming SIH", layout="wide")
    if "user" not in st.session_state: st.session_state["user"] = None
    if "lang" not in st.session_state: st.session_state["lang"] = "en"

    if st.session_state["user"]:
        dashboard()
    else:
        login_page()

if __name__=="__main__":
    main()
