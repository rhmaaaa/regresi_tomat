import pandas as pd
import joblib
import streamlit as st

st.sidebar.title("Machine Learning")
st.sidebar.success("Dibuat dengan :fire: oleh Rahma Nur Sabila")

st.set_page_config(
	page_title = "Regresi Penjualan Tomat",
	page_icon = "tomato:"
)

st.title("Regresi Penjualan Tomat")
st.markdown("Aplikasi machine learning regression untuk menghitung total penjualan tomat berdasarkan fitur 'Harga', 'Hari','Cuaca', dan 'promo'")
model_forest = joblib.load("model_forest.joblib")

harga = st.slider("Harga",0, 20000, 70000)
hari = st.selectbox("Hari",["Senin","selasa","Rabu","Kamis","Jum'at","Sabtu","Minggu"])
cuaca = st.selectbox("Cuaca", ["Cerah","Berawan","Mendung","Hujan"])
promo = st.pills("Promo", ["Ya","Tidak"],default="Tidak")

if st.button("Prediksi"):
	data_baru = pd.DataFrame([[harga,hari,cuaca,promo]],
columns=["Harga","Hari","Cuaca","Promo"])
	prediksi = model_forest.predict(data_baru)[0]
	st.success(f"Model memprediksi total penjualan **{prediksi:.0f}**")
st.balloons()