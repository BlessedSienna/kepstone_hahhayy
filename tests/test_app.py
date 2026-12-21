import pytest
from streamlit.testing.v1 import AppTest

from reference.ntp import NtpSync, NtpUnavailable
from sessions import Session, list_watches, save_session
from ui.format import signed

START = 1_797_500_000.0


def page(name):
    return AppTest.from_string(f"import ui.{name} as page\npage.render()", default_timeout=300)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    import time
    monkeypatch.setenv("JAM_SESSIONS_DIR", str(tmp_path / "sessions"))
    monkeypatch.setattr("ui.state.query_ntp",
                        lambda: NtpSync(1.76, 0.012, "time.google.com", time.time()))
    return tmp_path / "sessions"


def texts(elements):
    return " ".join(str(e.value) for e in elements)


def test_signed_uses_indonesian_decimal_comma():
    assert (signed(5.04), signed(-0.25, 2), signed(0.0)) == ("+5,0", "-0,25", "+0,0")


def test_negative_zero_is_not_shown_as_minus():
    assert signed(-0.01) == "+0,0"


def test_app_entry_opens():
    at = AppTest.from_file("../src/app.py", default_timeout=60).run()
    assert not at.exception


@pytest.mark.parametrize("name", ["code_page", "measure_page", "result_page"])
def test_each_page_opens_without_exception(name):
    at = page(name).run()
    assert not at.exception
    assert at.title


def test_code_page_shows_laptop_clock_error():
    assert "+1,760" in texts(page("code_page").run().metric)


def test_ntp_failure_shows_message_and_no_code(monkeypatch):
    def fail():
        raise NtpUnavailable("Tidak ada server NTP yang merespons.")

    monkeypatch.setattr("ui.state.query_ntp", fail)
    at = page("code_page").run()
    assert "Tidak ada server NTP" in texts(at.error)
    assert not at.exception and not at.metric and not at.get("iframe")


def open_video(path):
    at = page("measure_page").run()
    at.radio[0].set_value("Path file").run()
    return at.text_input[0].set_value(str(path)).run()


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_measure_from_path_shows_result_and_saves(make_clip, isolated):
    path, _ = make_clip(rate_s_per_day=5, offset_s=10, tilt_deg=8, noise_sigma=6, blur_px=2)
    at = button(open_video(path), "Ukur jam ini").click().run()
    assert not at.exception and not at.error
    shown = next(m.value for m in at.metric if m.label == "Selisih terhadap NTP")
    assert float(shown.split(" ")[0].replace(",", ".")) == pytest.approx(10, abs=0.1)
    assert "NTP (kode waktu)" in texts(at.caption)

    name = next(t for t in at.text_input if t.label == "Nama jam")
    at = name.set_value("Seiko 5").run()
    at = button(at, "Simpan sesi").click().run()
    assert at.success and list_watches(isolated) == ["Seiko 5"]


def test_camera_clock_result_cannot_be_saved(make_clip):
    path, _ = make_clip(tilt_deg=8, noise_sigma=6, blur_px=2, beacon=False)
    at = button(open_video(path), "Ukur jam ini").click().run()
    assert "Kode waktu NTP tidak terbaca" in texts(at.warning)
    assert "tidak diketahui" in texts(at.metric)
    assert button(at, "Simpan sesi").disabled


def test_bad_video_shows_message_not_traceback(tmp_path):
    bad = tmp_path / "rusak.mp4"
    bad.write_bytes(b"bukan video")
    at = open_video(bad)
    assert at.error and not at.exception


def test_result_page_shows_pair_rate(isolated):
    for t, offset in ((START, 10.0), (START + 21600, 11.25)):
        save_session(Session("Seiko 5", t, offset, 0.05, "NTP (kode waktu)"), isolated)
    at = page("result_page").run()
    assert not at.exception
    assert "+5,0 ± 0,6 s/d" in texts(at.metric)
    assert "di dalam rentang" in texts(at.metric)


def test_result_page_repeats_session_warnings(isolated):
    save_session(Session("A", START, 10.0, 0.05, "x", ["Posisi jam bergeser"]), isolated)
    save_session(Session("A", START + 21600, 11.0, 0.05, "x"), isolated)
    assert "Posisi jam bergeser" in texts(page("result_page").run().warning)


def test_result_page_with_one_session_asks_for_second(isolated):
    save_session(Session("Seiko 5", START, 10.0, 0.05, "NTP (kode waktu)"), isolated)
    at = page("result_page").run()
    assert "+10,00" in texts(at.metric)
    assert "Rekam sekali lagi" in texts(at.info)


def test_result_page_empty():
    assert "Belum ada sesi" in texts(page("result_page").run().info)
