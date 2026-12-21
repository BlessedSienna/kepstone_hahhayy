from types import SimpleNamespace

import ntplib
import pytest

from reference.ntp import NtpSync, NtpUnavailable, query_ntp


class FakeClient:
    """Membalas sesuai daftar per server; Exception dilempar."""

    def __init__(self, replies):
        self.replies = {host: list(items) for host, items in replies.items()}

    def request(self, host, version=3, timeout=5):
        reply = self.replies[host].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(offset=reply[0], delay=reply[1])


def test_picks_lowest_delay():
    client = FakeClient({
        "id.pool.ntp.org": [(0.30, 0.200), (0.12, 0.015), (0.25, 0.090)],
        "time.google.com": [(0.20, 0.050)] * 3,
    })
    sync = query_ntp(client=client, clock=lambda: 1000.0)
    assert (sync.offset_s, sync.delay_s, sync.synced_at) == (0.12, 0.015, 1000.0)


def test_survives_one_dead_server():
    client = FakeClient({
        "id.pool.ntp.org": [ntplib.NTPException("timeout")] * 3,
        "time.google.com": [(0.20, 0.050)] * 3,
    })
    assert query_ntp(client=client).server == "time.google.com"


@pytest.mark.parametrize("error", [ntplib.NTPException("timeout"), OSError("DNS gagal")])
def test_all_servers_fail(error):
    client = FakeClient({"id.pool.ntp.org": [error] * 3, "time.google.com": [error] * 3})
    with pytest.raises(NtpUnavailable):
        query_ntp(client=client)


def test_stale_after_ten_minutes():
    sync = NtpSync(0, 0.01, "x", synced_at=1000)
    assert not sync.is_stale(1599)
    assert sync.is_stale(1601)
