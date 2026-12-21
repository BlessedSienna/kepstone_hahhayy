"""Kode waktu: 48 bit waktu Unix (ms) + CRC-16 dalam grid 8x8, MSB dulu, 1 = hitam."""
import numpy as np

CODE_PERIOD_MS = 100


def crc16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = (crc << 1) ^ 0x1021 if crc & 0x8000 else crc << 1
            crc &= 0xFFFF
    return crc


def encode_time(unix_ms: int) -> np.ndarray:
    if not 0 <= unix_ms < 2**48:
        raise ValueError(f"Waktu di luar rentang 48 bit: {unix_ms}")
    payload = int(unix_ms).to_bytes(6, "big")
    packed = payload + crc16(payload).to_bytes(2, "big")
    return np.unpackbits(np.frombuffer(packed, np.uint8)).reshape(8, 8)


def decode_bits(bits) -> int | None:
    packed = np.packbits(np.asarray(bits, np.uint8).ravel()).tobytes()
    payload, crc = packed[:6], int.from_bytes(packed[6:], "big")
    return int.from_bytes(payload, "big") if crc16(payload) == crc else None
