"""Format angka dan waktu untuk tampilan berbahasa Indonesia."""
from datetime import datetime


def number(value, digits=1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def signed(value, digits=1) -> str:
    rounded = round(value, digits) + 0.0  # + 0.0 menghilangkan nol negatif
    return f"{rounded:+.{digits}f}".replace(".", ",")


def local_time(unix_s) -> str:
    return datetime.fromtimestamp(unix_s).strftime("%d/%m/%Y %H.%M")
