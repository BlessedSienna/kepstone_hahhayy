import json
import re
import shutil
import subprocess

import pytest

from beacon.codec import encode_time
from beacon.image import MARKER_ORIGINS, marker_modules
from beacon.page import SimWatch, build_page, sim_offset
from reference.ntp import NtpSync
from vision.angle import wrap30

T = 1_797_500_000.0
SYNC = NtpSync(offset_s=1.76, delay_s=0.012, server="time.google.com", synced_at=T)


def config(page):
    return json.loads(re.search(r'<script id="config" type="application/json">(.*?)</script>',
                                page, re.S).group(1))


@pytest.mark.skipif(shutil.which("node") is None, reason="node tidak ada")
def test_js_code_matches_python():
    page = build_page(SYNC)
    codec = re.search(r"// codec-start(.*?)// codec-end", page, re.S).group(1)
    times = [1_797_500_000_100 + i * 7_919_000_300 for i in range(20)] + [0, 2**48 - 1]
    script = codec + f"\nconsole.log(JSON.stringify({times}.map(encodeTime)));"
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == [encode_time(t).ravel().tolist() for t in times]


def test_sim_offset_grows_at_rate():
    sim = SimWatch(rate_s_per_day=8)
    assert wrap30(sim_offset(T + 43200, sim) - sim_offset(T, sim)) == pytest.approx(4, abs=1e-4)


def test_page_contains_sync_and_layout():
    data = config(build_page(SYNC))
    assert data["offsetMs"] == pytest.approx(1760)
    assert data["syncedAtMs"] == T * 1000
    assert data["maxAgeMs"] == 600_000
    assert data["markers"][2]["origin"] == list(MARKER_ORIGINS[2])
    assert data["markers"][2]["modules"] == marker_modules(2).tolist()
    assert data["sim"] is None


def test_page_with_sim_watch():
    assert config(build_page(SYNC, SimWatch(240)))["sim"]["rate"] == 240
