"""TEA crypto, RAW/RAW4TFT container parser, and firmware catalog."""
from __future__ import annotations

import hashlib
import os
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_TEA_KEY = bytes([
    0xFE, 0x80, 0x1C, 0xB2,
    0xD1, 0xEF, 0x41, 0xA6,
    0xA4, 0x17, 0x31, 0xF5,
    0xA0, 0x68, 0x24, 0xF0,
])
DELTA = 0x9E3779B9
ROUNDS = 32

DEFAULT_ASSETS_DIR = Path(
    os.environ.get("EMU_ASSETS_DIR", str(Path(__file__).resolve().parent.parent / "assets"))
)


def _update_key(key: List[int]) -> List[int]:
    res = []
    for idx in range(4):
        val = key[idx]
        upd = 0
        for bidx in range(4):
            src = (val >> (bidx * 8)) & 0xFF
            tr = (src + idx * 4 + bidx) & 0xFF
            upd |= tr << (bidx * 8)
        res.append(upd)
    return res


def tea_checksum(data: bytes | bytearray, length: int) -> int:
    s = 0
    for off in range(0, length, 4):
        s = (s + struct.unpack_from("<I", data, off)[0]) & 0xFFFFFFFF
    folded = ((s >> 16) & 0xFFFF) | ((s & 0xFFFF) << 16)
    return (~folded) & 0xFFFFFFFF


def tea_decrypt_prefix(buf: bytes, nbytes: int = 32, key_bytes: bytes = DEFAULT_TEA_KEY) -> bytes:
    """Fast prefix-only TEA decrypt (first <=1024 bytes) for instant catalog listing."""
    n = min(len(buf) & ~7, max(8, (nbytes + 7) & ~7))
    out = bytearray(n)
    key = list(struct.unpack("<4I", key_bytes))
    prev0 = prev1 = 0
    processed = 0
    for off in range(0, n, 8):
        if processed == 1024:
            key = _update_key(key)
            processed = 0
        y, z = struct.unpack_from("<2I", buf, off)
        orig_y, orig_z = y, z
        s = (DELTA * ROUNDS) & 0xFFFFFFFF
        k0, k1, k2, k3 = key
        for _ in range(ROUNDS):
            z = (z - ((((y << 4) + k2) & 0xFFFFFFFF) ^ ((y + s) & 0xFFFFFFFF) ^ (((y >> 5) + k3) & 0xFFFFFFFF))) & 0xFFFFFFFF
            y = (y - ((((z << 4) + k0) & 0xFFFFFFFF) ^ ((z + s) & 0xFFFFFFFF) ^ (((z >> 5) + k1) & 0xFFFFFFFF))) & 0xFFFFFFFF
            s = (s - DELTA) & 0xFFFFFFFF
        struct.pack_into("<2I", out, off, y ^ prev0, z ^ prev1)
        prev0, prev1 = orig_y, orig_z
        processed += 8
    return bytes(out)


def inspect_firmware_fast(path: str | Path) -> Dict[str, object]:
    """Read only the first 64 bytes to classify a firmware in <0.2ms (avoids decrypting 20MB on list)."""
    p = Path(path).resolve()
    size = p.stat().st_size
    with p.open("rb") as f:
        head = f.read(64)
    if head.startswith(b"RAW"):
        plain = head
    else:
        sp0, rst0 = struct.unpack_from("<2I", head, 0) if len(head) >= 8 else (0, 0)
        if (sp0 & 0xFFF00000) == 0x20000000 and 0x00010400 <= rst0 < 0x00080000 and (rst0 & 1) == 1:
            return {
                "name": p.name,
                "kind": "DIS",
                "tag": "DEV_RAW_CM33",
                "size": size,
                "path": str(p),
            }
        plain = tea_decrypt_prefix(head, 32)
    if plain.startswith(b"RAW"):
        tag = plain[0:12].rstrip(b"\x00").decode("ascii", errors="replace")
        kind = "TFT" if tag.startswith("RAW4TFT") else "DIS"
    else:
        sp, reset = struct.unpack_from("<2I", plain, 0) if len(plain) >= 8 else (0, 0)
        is_cm = (sp & 0xFF000000) == 0x20000000 and (reset & 1) == 1
        tag = "CORTEXM_RAW" if is_cm else (
            "".join(chr(b) if 32 <= b < 127 else "" for b in plain[:8]) or "RAW_BIN"
        )
        kind = "LEGACY"
    return {
        "name": p.name,
        "kind": kind,
        "tag": tag,
        "size": size,
        "path": str(p),
    }


def tea_decrypt(buf: bytes, key_bytes: bytes = DEFAULT_TEA_KEY) -> bytes:
    if len(buf) == 0 or len(buf) % 8 != 0:
        raise ValueError(f"Encrypted firmware length must be multiple of 8, got {len(buf)}")
    out = bytearray(len(buf))
    key = list(struct.unpack("<4I", key_bytes))
    prev0 = prev1 = 0
    processed = 0
    for off in range(0, len(buf), 8):
        if processed == 1024:
            key = _update_key(key)
            processed = 0
        y, z = struct.unpack_from("<2I", buf, off)
        orig_y, orig_z = y, z
        s = (DELTA * ROUNDS) & 0xFFFFFFFF
        k0, k1, k2, k3 = key
        for _ in range(ROUNDS):
            z = (z - ((((y << 4) + k2) & 0xFFFFFFFF) ^ ((y + s) & 0xFFFFFFFF) ^ (((y >> 5) + k3) & 0xFFFFFFFF))) & 0xFFFFFFFF
            y = (y - ((((z << 4) + k0) & 0xFFFFFFFF) ^ ((z + s) & 0xFFFFFFFF) ^ (((z >> 5) + k1) & 0xFFFFFFFF))) & 0xFFFFFFFF
            s = (s - DELTA) & 0xFFFFFFFF
        struct.pack_into("<2I", out, off, y ^ prev0, z ^ prev1)
        prev0, prev1 = orig_y, orig_z
        processed += 8
    exp = struct.unpack_from("<I", out, len(out) - 4)[0]
    act = tea_checksum(out, len(out) - 4)
    if exp != act:
        raise ValueError(f"TEA checksum mismatch: expected {exp:#x}, got {act:#x}")
    return bytes(out[:-4])


def tea_encrypt(plain: bytes, key_bytes: bytes = DEFAULT_TEA_KEY) -> bytes:
    aligned = (len(plain) + 3) & ~3
    if (aligned & 7) == 0:
        aligned += 4
    padded = bytearray(aligned + 4)
    padded[:len(plain)] = plain
    chk = tea_checksum(padded, aligned)
    struct.pack_into("<I", padded, aligned, chk)
    out = bytearray(len(padded))
    key = list(struct.unpack("<4I", key_bytes))
    prev0 = prev1 = 0
    processed = 0
    for off in range(0, len(padded), 8):
        if processed == 1024:
            key = _update_key(key)
            processed = 0
        y = struct.unpack_from("<I", padded, off)[0] ^ prev0
        z = struct.unpack_from("<I", padded, off + 4)[0] ^ prev1
        s = 0
        k0, k1, k2, k3 = key
        for _ in range(ROUNDS):
            s = (s + DELTA) & 0xFFFFFFFF
            y = (y + ((((z << 4) + k0) & 0xFFFFFFFF) ^ ((z + s) & 0xFFFFFFFF) ^ (((z >> 5) + k1) & 0xFFFFFFFF))) & 0xFFFFFFFF
            z = (z + ((((y << 4) + k2) & 0xFFFFFFFF) ^ ((y + s) & 0xFFFFFFFF) ^ (((y >> 5) + k3) & 0xFFFFFFFF))) & 0xFFFFFFFF
        struct.pack_into("<2I", out, off, y, z)
        prev0, prev1 = y, z
        processed += 8
    return bytes(out)


@dataclass
class FirmwareImage:
    name: str
    path: Path
    kind: str               # "DIS" or "TFT"
    tag: str                # e.g. "RAW MZMIXVC1", "RAW D3X2FCT", "RAW4TFT"
    plain: bytes            # Full decrypted image (including 0x400 header)
    payload: bytes          # Payload starting at header offset (0x400)
    payload_offset: int
    header_crc: int
    crc_valid: bool
    initial_sp: int
    reset_vector: int
    version_string: str
    sha256: str
    encrypted_raw: bytes


_FW_CACHE: Dict[tuple[str, int, int], FirmwareImage] = {}


def load_firmware(path: str | Path) -> FirmwareImage:
    p = Path(path).resolve()
    st = p.stat()
    cache_key = (str(p), st.st_mtime_ns, st.st_size)
    if cache_key in _FW_CACHE:
        return _FW_CACHE[cache_key]
    raw = p.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()

    # Accept encrypted (.bin), decrypted RAW container, OR bare developer Cortex-M33 .bin
    if raw.startswith(b"RAW"):
        plain = raw
    else:
        sp0, rst0 = struct.unpack_from("<2I", raw, 0) if len(raw) >= 8 else (0, 0)
        if (sp0 & 0xFFF00000) == 0x20000000 and 0x00010400 <= rst0 < 0x00080000 and (rst0 & 1) == 1:
            # Bare compiled ARM Cortex-M33 DIS binary (e.g. GCC/Keil objcopy output starting at 0x00010400)
            ver = ""
            for m in re.finditer(rb"\d+\.\d+\.\d+\(\([^)]{4,64}\)[0-9a-fA-F]{6,12}\)", raw):
                ver = m.group().decode("ascii", errors="replace")
                break
            padded_plain = (b"\x00" * 0x400) + raw
            img = FirmwareImage(
                name=p.name,
                path=p,
                kind="DIS",
                tag="DEV_RAW_CM33",
                plain=padded_plain,
                payload=raw,
                payload_offset=0x400,
                header_crc=zlib.crc32(raw) & 0xFFFFFFFF,
                crc_valid=True,
                initial_sp=sp0,
                reset_vector=rst0,
                version_string=ver,
                sha256=sha256,
                encrypted_raw=raw,
            )
            _FW_CACHE[cache_key] = img
            return img
        plain = tea_decrypt(raw)

    if not plain.startswith(b"RAW"):
        # Legacy / alternative container (e.g. F90M STM32 raw or D2X5 TFT egg)
        sp, reset = struct.unpack_from("<2I", plain, 0) if len(plain) >= 8 else (0, 0)
        is_cm = (sp & 0xFF000000) == 0x20000000 and (reset & 1) == 1
        tag_fallback = "CORTEXM_RAW" if is_cm else (
            "".join(chr(b) if 32 <= b < 127 else "" for b in plain[:8]) or "RAW_BIN"
        )
        img = FirmwareImage(
            name=p.name,
            path=p,
            kind="LEGACY",
            tag=tag_fallback,
            plain=plain,
            payload=plain,
            payload_offset=0,
            header_crc=0,
            crc_valid=True,
            initial_sp=sp if is_cm else 0,
            reset_vector=reset if is_cm else 0,
            version_string="",
            sha256=sha256,
            encrypted_raw=raw,
        )
        _FW_CACHE[cache_key] = img
        return img

    tag_raw = plain[0:12]
    tag = tag_raw.rstrip(b"\x00").decode("ascii", errors="replace")
    plen, hcrc, _, offset = struct.unpack_from("<4I", plain, 12)
    payload = plain[offset:offset + plen]

    if tag.startswith("RAW4TFT"):
        kind = "TFT"
        md5_hdr = plain[0x1C:0x2C]
        crc_valid = (hashlib.md5(payload).digest() == md5_hdr)
    else:
        kind = "DIS"
        crc_valid = ((zlib.crc32(payload) & 0xFFFFFFFF) == hcrc)

    sp, reset = struct.unpack_from("<2I", payload, 0)

    # Extract firmware release string
    ver = ""
    for m in re.finditer(rb"\d+\.\d+\.\d+\(\([^)]{4,64}\)[0-9a-fA-F]{6,12}\)", payload):
        ver = m.group().decode("ascii", errors="replace")
        break

    img = FirmwareImage(
        name=p.name,
        path=p,
        kind=kind,
        tag=tag,
        plain=plain,
        payload=payload,
        payload_offset=offset,
        header_crc=hcrc,
        crc_valid=crc_valid,
        initial_sp=sp,
        reset_vector=reset,
        version_string=ver,
        sha256=sha256,
        encrypted_raw=raw,
    )
    _FW_CACHE[cache_key] = img
    return img


LOCAL_EXTRACTED_DIR = Path(__file__).resolve().parents[1] / "extracted_fw"


def discover_assets(assets_dir: Optional[Path] = None) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    d = assets_dir or DEFAULT_ASSETS_DIR
    if d.exists():
        for p in sorted(d.glob("*.bin")):
            out[p.name] = p
    include_local = assets_dir is None or d.resolve() == DEFAULT_ASSETS_DIR.resolve()
    if include_local and LOCAL_EXTRACTED_DIR.exists():
        for p in sorted(LOCAL_EXTRACTED_DIR.rglob("*.bin")):
            out[p.name] = p
    return out
