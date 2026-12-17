"""Offset clock laptop terhadap NTP."""
import time
from dataclasses import dataclass

import ntplib

DEFAULT_SERVERS = ("id.pool.ntp.org", "time.google.com")
MAX_AGE_S = 600
TIMEOUT_S = 2


class NtpUnavailable(Exception):
    pass


@dataclass(frozen=True)
class NtpSync:
    offset_s: float
    delay_s: float
    server: str
    synced_at: float

    def is_stale(self, now) -> bool:
        return now - self.synced_at > MAX_AGE_S


def query_ntp(servers=DEFAULT_SERVERS, samples=3, client=None, clock=time.time) -> NtpSync:
    """Ambil sampel dengan delay terkecil, karena galat offset paling besar delay/2."""
    client = client or ntplib.NTPClient()
    best = None
    for server in servers:
        for _ in range(samples):
            try:
                reply = client.request(server, version=3, timeout=TIMEOUT_S)
            except (ntplib.NTPException, OSError):
                continue
            if best is None or reply.delay < best.delay_s:
                best = NtpSync(reply.offset, reply.delay, server, clock())
    if best is None:
        raise NtpUnavailable("Tidak ada server NTP yang merespons. Periksa koneksi internet.")
    return best
