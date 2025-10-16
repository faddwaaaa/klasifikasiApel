import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.set_page_config(
    page_title="Klasifikasi Apel",
    page_icon="🍎"
)

model = joblib.load("model_klasifikasi_apel.joblib")

st.title("🍎 Klasifikasi Apel")
st.markdown("Aplikasi Machine Learning untuk **Klasifikasi Apel**")

ukuran = st.slider("Ukuran", 0.0, 15.0, 4.0, step=0.1)
berat = st.slider("Berat", 0.0, 300.0, 120.0, step=0.1)
kadargl = st.slider("Kadar Gula", 0.0, 20.0, 7.0, step=0.1)
kadarair = st.slider("Kadar Air", 0.0, 100.0, 30.0, step=0.1)
warna = st.pills("Warna", ["hijau", "kuning", "merah"], default="merah")
tekstur = st.pills("Tekstur", ["kasar", "halus"], default="halus")
aroma = st.pills("Aroma", ["lemah", "sedang", "kuat"], default="sedang")

if st.button("Prediksi", type="primary"):
    data_baru = pd.DataFrame([[ukuran, berat, warna, kadargl, kadarair, tekstur, aroma]],
                         columns=["ukuran_cm","berat_gram","warna","kadar_gula","kadar_air","tekstur","aroma"])
    prediksi = model.predict(data_baru)[0]
    presentase = max(model.predict_proba(data_baru)[0])
    if prediksi == "manis":
        st.success(f"Prediksi Kualitas Apel: {prediksi} (Keyakinan: {presentase:.2f}%)")
    else:
        st.error(f"Prediksi Kualitas Apel: {prediksi} (Keyakinan: {presentase:.2f}%)")
    st.balloons()

st.divider()
st.caption("Dibuat dengan 🍎 oleh Fadwa Pamulasih")