"""WAV chunk layout cases that do not need the native library."""

import struct

from moonshine_voice.utils import load_wav_file


def _chunk(chunk_id, payload):
    pad = b"\x00" if len(payload) % 2 else b""
    return chunk_id + struct.pack("<I", len(payload)) + payload + pad


def _wav(chunks):
    body = b"WAVE" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def test_load_wav_file_skips_the_pad_byte_after_an_odd_sized_chunk(tmp_path):
    samples = (0, 16384, -16384, 32767, -32768)
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    data = b"".join(struct.pack("<h", value) for value in samples)
    path = tmp_path / "odd-list.wav"
    path.write_bytes(_wav([
        _chunk(b"LIST", b"abc"),
        _chunk(b"fmt ", fmt),
        _chunk(b"data", data),
    ]))

    audio, sample_rate = load_wav_file(path)

    assert sample_rate == 16000
    assert audio == [value / 32768.0 for value in samples]
