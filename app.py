import streamlit as st
import pandas as pd
import pickle
import gdown
import os
import numpy as np

# -- 1. KONFIGURASI DOWNLOAD DARI GOOGLE DRIVE --
# ID file sudah saya masukkan langsung sesuai link yang kamu berikan
file_id = '1OapV9zlMp3hnUFzvpVSFnowiW92lPMz8' 
url = f'https://drive.google.com/uc?id={file_id}'
output_model = 'model_rf.pkl'

@st.cache_resource
def load_assets_and_model():
    if not os.path.exists(output_model):
        with st.spinner('Sedang mengunduh model (300MB), mohon tunggu sebentar...'):
            gdown.download(url, output_model, quiet=False)
    
    with open(output_model, 'rb') as f:
        model = pickle.load(f)
        
    with open('assets.pkl', 'rb') as f:
        assets = pickle.load(f)
        
    return model, assets

try:
    model_rf, assets = load_assets_and_model()
    features = assets['features']
    encoders = assets['encoders']
except Exception as e:
    st.error(f"Gagal memuat sistem: {e}")
    st.stop()

# -- 2. TAMPILAN UI --
st.set_page_config(page_title="Diamond Price Predictor", layout="wide")
st.title("Prediksi Harga Berlian 💎")
st.write("Aplikasi ini menggunakan model **Random Forest** yang disimpan di Google Drive.")

# -- 3. FORM INPUT USER --
with st.form("input_diamond"):
    st.subheader("📋 Masukkan Karakteristik Berlian")
    col1, col2 = st.columns(2)
    
    with col1:
        carat = st.number_input("Carat Weight", min_value=0.1, max_value=10.0, value=0.23, step=0.01)
        cut_opt = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
        color_opt = ["J", "I", "H", "G", "F", "E", "D"]
        clarity_opt = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
        
        cut = st.selectbox("Cut Quality", options=cut_opt)
        color = st.selectbox("Color Grade", options=color_opt)
        clarity = st.selectbox("Clarity Grade", options=clarity_opt)
        
    with col2:
        depth = st.number_input("Total Depth %", min_value=40.0, max_value=80.0, value=61.5)
        table = st.number_input("Table Width %", min_value=40.0, max_value=90.0, value=55.0)
        x = st.number_input("Length (X) mm", value=3.95)
        y = st.number_input("Width (Y) mm", value=3.98)
        z = st.number_input("Height (Z) mm", value=2.43)
        
    predict_btn = st.form_submit_button("💰 Hitung Estimasi Harga")

# -- 4. PROSES PREDIKSI --
if predict_btn:
    input_data = None # Inisialisasi awal agar tidak NameError
    try:
        # Encode kategori menjadi angka
        c_encoded = int(encoders['cut'].transform([cut])[0])
        col_encoded = int(encoders['color'].transform([color])[0])
        cla_encoded = int(encoders['clarity'].transform([clarity])[0])

        # Susun DataFrame
        input_data = pd.DataFrame([[
            float(carat), 
            c_encoded, 
            col_encoded, 
            cla_encoded, 
            float(depth), 
            float(table), 
            float(x), 
            float(y), 
            float(z)
        ]], columns=features)
        
        # Eksekusi Prediksi
        prediction = model_rf.predict(input_data)[0]

        st.success(f"### Estimasi Harga: ${prediction:,.2f}")
        st.info(f"Model: Random Forest | Akurasi (R2): 98.37% | MAE: $188.16")
        
    except Exception as e:
        st.error(f"Terjadi kesalahan saat memproses prediksi: {e}")
        if input_data is not None:
            st.write("Data terakhir yang diproses:", input_data)