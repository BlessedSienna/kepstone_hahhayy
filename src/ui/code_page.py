"""Halaman Kode Waktu: layar yang direkam bersama jam."""
import streamlit as st

from beacon.page import SimWatch, build_page
from reference.ntp import NtpUnavailable
from ui.format import number, signed
from ui.state import current_sync


def render():
    st.title("Kode Waktu")
    st.write("Letakkan jam di samping kode, lalu rekam keduanya dengan HP selama 1 menit. "
             "Pakai penyangga supaya HP tidak bergeser.")

    controls, stats = st.columns([1, 1], gap="large")
    with controls:
        refresh = st.button("Sinkronkan NTP")
        simulate = st.toggle("Tampilkan jam simulasi",
                             help="Jam di layar dengan laju yang Anda tentukan, untuk menguji "
                                  "apakah hasil ukur sesuai dengan nilai yang sudah diketahui.")
        rate = st.number_input("Laju jam simulasi (s/d)", -300.0, 300.0, 240.0, 5.0,
                               disabled=not simulate)
    try:
        sync = current_sync(refresh)
    except NtpUnavailable as error:
        st.error(f"{error} Kode waktu tidak ditampilkan karena belum ada acuan NTP.")
        return

    with stats:
        st.metric("Clock laptop perlu dikoreksi", f"{signed(sync.offset_s, 3)} detik")
        st.caption(f"Server {sync.server}, waktu tempuh {number(sync.delay_s * 1000, 0)} ms. "
                   "Berlaku 10 menit.")
    st.iframe(build_page(sync, SimWatch(rate) if simulate else None), height=720)
