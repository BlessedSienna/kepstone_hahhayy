"""Jalankan dengan: streamlit run src/app.py"""
import streamlit as st

from ui import code_page, measure_page, result_page

st.set_page_config(page_title="Akurasi Jam Tangan", layout="wide")
st.navigation([
    st.Page(code_page.render, title="Kode Waktu", default=True),
    st.Page(measure_page.render, title="Ukur", url_path="ukur"),
    st.Page(result_page.render, title="Hasil", url_path="hasil"),
]).run()
