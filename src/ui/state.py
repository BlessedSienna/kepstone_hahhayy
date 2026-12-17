"""Keadaan yang dipakai bersama oleh beberapa halaman."""
import os
import time
from pathlib import Path

import streamlit as st

from reference.ntp import NtpSync, query_ntp

PROJECT = Path(__file__).resolve().parents[2]


def sessions_dir() -> Path:
    return Path(os.environ.get("JAM_SESSIONS_DIR", PROJECT / "data" / "sessions"))


def current_sync(refresh=False) -> NtpSync:
    """Sinkronisasi NTP yang masih berlaku; query ulang jika kedaluwarsa."""
    sync = st.session_state.get("sync")
    if refresh or sync is None or sync.is_stale(time.time()):
        with st.spinner("Menghubungi server NTP"):
            sync = query_ntp()
        st.session_state["sync"] = sync
    return sync
