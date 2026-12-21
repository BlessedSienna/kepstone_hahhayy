"""Jalankan dengan: streamlit run src/app.py"""
import streamlit as st

from ui import measure_page

st.set_page_config(page_title="Akurasi Jam Tangan", layout="wide")
st.navigation([
    st.Page(measure_page.render, title="Ukur", default=True),
]).run()
