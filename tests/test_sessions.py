from sessions import Session, list_watches, load_sessions, save_session


def session(watch="Seiko 5", t_mid=1000.0, offset=2.0):
    return Session(watch, t_mid, offset, 0.05, "NTP (kode waktu)")


def test_session_roundtrip_with_windows_forbidden_name(tmp_path):
    saved = session("Seiko 5/SNK:809")
    save_session(saved, tmp_path)
    assert list_watches(tmp_path) == ["Seiko 5/SNK:809"]
    assert load_sessions("Seiko 5/SNK:809", tmp_path) == [saved]


def test_warnings_are_stored(tmp_path):
    save_session(Session("A", 1.0, 2.0, 0.05, "x", ["Posisi jam bergeser"]), tmp_path)
    assert load_sessions("A", tmp_path)[0].warnings == ["Posisi jam bergeser"]


def test_names_that_look_alike_stay_separate(tmp_path):
    save_session(session("A/B", offset=1.0), tmp_path)
    save_session(session("A:B", offset=2.0), tmp_path)
    assert [s.offset_s for s in load_sessions("A/B", tmp_path)] == [1.0]


def test_sessions_sorted_by_time(tmp_path):
    for t in (3000.0, 1000.0, 2000.0):
        save_session(session(t_mid=t), tmp_path)
    assert [s.t_mid for s in load_sessions("Seiko 5", tmp_path)] == [1000.0, 2000.0, 3000.0]


def test_saving_same_recording_twice_keeps_one(tmp_path):
    save_session(session(offset=2.0), tmp_path)
    save_session(session(offset=2.1), tmp_path)
    assert [s.offset_s for s in load_sessions("Seiko 5", tmp_path)] == [2.1]


def test_empty_folder(tmp_path):
    assert list_watches(tmp_path / "belum_ada") == []
    assert load_sessions("x", tmp_path / "belum_ada") == []


def test_damaged_file_is_skipped(tmp_path):
    save_session(session(), tmp_path)
    (tmp_path / "rusak.json").write_text("{", encoding="utf8")
    assert list_watches(tmp_path) == ["Seiko 5"]
