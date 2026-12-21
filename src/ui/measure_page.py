import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import streamlit as st
from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer

from capture.source import VideoError, VideoFileSource
from capture.camera import LiveRecorder
from pipeline import MeasurementRejected, measure, propose_dial
from reference.file_clock import FileClockReference
from reference.live import LiveFrameReference
from ui.charts import error_chart, residual_chart
from ui.format import number, signed

VIDEO_TYPES = ["mp4", "mov", "m4v", "avi", "mkv", "webm"]


@dataclass(frozen=True)
class Clip:
    key: str
    path: Path


def render():
    st.title("Ukur rate watch")
    st.write(
        "Unggah video watch. Aplikasi akan mencari dial dan jarum detik otomatis, melacak "
        "satu putaran penuh dari posisi awal mana pun, lalu menghitung rate dari periodenya."
    )
    st.caption(
        "Tidak perlu QR, titik angka 12, atau pemetaan dial manual. Rekam sekitar 65 detik "
        "agar video mencakup satu putaran penuh."
    )

    mode = st.radio("Sumber video", ["Kamera langsung", "Unggah video"], horizontal=True)
    if mode == "Kamera langsung":
        _render_camera()
        return

    uploaded = st.file_uploader("Taruh video di sini", type=VIDEO_TYPES)
    if uploaded is None:
        st.info("Pilih video watch yang memperlihatkan seluruh dial dan jarum detik selama sekitar 65 detik.")
        return
    _analyze(_save_upload(uploaded), FileClockReference())


@st.fragment(run_every=1)
def _render_camera():
    recorder = st.session_state.get("live_recorder")
    if recorder is None:
        recorder = LiveRecorder()
        st.session_state["live_recorder"] = recorder

    clip = st.session_state.get("live_clip")
    if clip is not None:
        _show_live_clip(clip)
        if st.button("Rekam lagi"):
            st.session_state["live_clip"] = None
            recorder.clip = None
            st.rerun(scope="fragment")
        return

    context = webrtc_streamer(
        key="watch-live-camera",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
        media_stream_constraints={"video": {"facingMode": "environment"}, "audio": False},
        desired_playing_state=True,
        media_toggle_controls=False,
        video_frame_callback=lambda frame: _record_frame(frame, recorder),
        async_processing=False,
    )
    if context.state.playing and not recorder.active and recorder.clip is None:
        if st.button("Mulai rekam (70 detik)", type="primary"):
            recorder.start(_work_dir() / "camera-live.mp4", duration_s=70)
            st.rerun(scope="fragment")
        st.caption("Preview kamera aktif. Atur posisi jam sampai seluruh dial terlihat, lalu mulai rekam.")
    if recorder.active:
        st.info("Sedang merekam. Kamera akan berhenti otomatis setelah 70 detik.")
    elif not context.state.playing:
        st.info("Menyalakan preview kamera… Izinkan akses kamera jika Edge memintanya.")

    if recorder.clip is not None:
        st.session_state["live_clip"] = recorder.clip
        st.rerun(scope="fragment")


def _show_live_clip(clip):
    key = f"live-{clip.path.stat().st_size}-{clip.path.stat().st_mtime_ns}-{len(clip.wall_times)}"
    _analyze(Clip(key, clip.path), LiveFrameReference(clip.wall_times, clip.timestamp_label))


def _record_frame(frame, recorder):
    image = frame.to_ndarray(format="bgr24")
    frame_time = None
    if frame.pts is not None and frame.time_base is not None:
        frame_time = float(frame.pts * frame.time_base)
    recorder.push(image, frame_time)
    return frame


def _analyze(clip, reference):
    try:
        source = VideoFileSource(clip.path)
    except VideoError as error:
        st.error(str(error))
        return

    if st.session_state.get("processed_video_key") != clip.key:
        st.session_state["measurement"] = None
        st.session_state["measurement_error"] = None
        with st.spinner("Mendeteksi dial dan jarum detik, lalu menghitung rate…"):
            dial = propose_dial(source)
            if dial is None:
                st.session_state["measurement_error"] = (
                    "Dial tidak berhasil ditemukan otomatis. Coba video dengan watch lebih besar "
                    "di dalam frame, dial terlihat utuh, kontras baik, dan kamera stabil."
                )
            else:
                try:
                    st.session_state["measurement"] = measure(
                        source, reference, dial, require_full_revolution=True
                    )
                except (MeasurementRejected, VideoError, ValueError) as error:
                    st.session_state["measurement_error"] = str(error)
        st.session_state["processed_video_key"] = clip.key

    if st.session_state.get("measurement_error"):
        st.error(st.session_state["measurement_error"])
        return
    measurement = st.session_state.get("measurement")
    if measurement is not None:
        _show_result(measurement)


def _save_upload(uploaded) -> Clip:
    key = f"upload-{uploaded.file_id}"
    saved = st.session_state.get("upload")
    if saved is None or saved.key != key:
        if saved is not None:
            saved.path.unlink(missing_ok=True)
        path = _work_dir() / f"upload{Path(uploaded.name).suffix.lower()}"
        with open(path, "wb") as target:
            shutil.copyfileobj(uploaded, target)
        saved = Clip(key, path)
        st.session_state["upload"] = saved
    return saved


def _work_dir() -> Path:
    if "work_dir" not in st.session_state:
        st.session_state["work_dir"] = Path(tempfile.mkdtemp(prefix="watch-rate-"))
    return st.session_state["work_dir"]


def _show_result(measurement):
    st.subheader("Hasil analisis")
    period, rate = st.columns(2)
    period.metric("Perkiraan satu putaran", f"{measurement.revolution_time_s:.4f} detik")
    rate.metric("Estimasi rate", f"{signed(measurement.fit.rate_s_per_day)} s/day",
                help="Positif berarti watch lebih cepat; negatif berarti lebih lambat.")
    st.caption(
        f"Rentang statistik ±2σ: {number(2 * measurement.fit.sigma_rate)} s/day. "
        f"Timestamp: {measurement.times.label}. Jarum terbaca di "
        f"{measurement.track.read_fraction:.0%} frame; R² "
        f"{number(measurement.fit.r2, 6)}."
    )
    st.info("Kamera langsung memakai timestamp tiap frame dari WebRTC. Mode upload memakai timestamp video.")
    for warning in measurement.warnings:
        st.warning(warning)
    for note in measurement.notes:
        st.caption(note)

    left, right = st.columns(2)
    left.pyplot(error_chart(measurement))
    right.pyplot(residual_chart(measurement))
