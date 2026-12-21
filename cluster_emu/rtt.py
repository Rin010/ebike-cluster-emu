"""SEGGER RTT bidirectional ring buffer reader/writer over Unicorn SRAM."""
from __future__ import annotations

import struct
from typing import Optional
from unicorn import Uc


class SeggerRttBridge:
    """Locates the 'SEGGER RTT' control block in SRAM and drains Up / feeds Down buffers."""

    MAGIC = b"SEGGER RTT\x00\x00\x00\x00\x00\x00"

    def __init__(self, uc: Uc, sram_base: int = 0x20000000, sram_size: int = 0x30000):
        self.uc = uc
        self.sram_base = sram_base
        self.sram_size = sram_size
        self.cb_addr: Optional[int] = None

    def find_control_block(self) -> Optional[int]:
        if self.cb_addr is not None:
            return self.cb_addr
        sram = bytes(self.uc.mem_read(self.sram_base, self.sram_size))
        idx = sram.find(self.MAGIC)
        if idx != -1:
            self.cb_addr = self.sram_base + idx
            return self.cb_addr
        return None

    def _up_desc_addr(self, channel: int = 0) -> Optional[int]:
        cb = self.find_control_block()
        if cb is None:
            return None
        max_up, _ = struct.unpack("<2I", self.uc.mem_read(cb + 16, 8))
        if channel >= max_up or max_up > 16:
            return None
        return cb + 24 + channel * 24

    def _down_desc_addr(self, channel: int = 0) -> Optional[int]:
        cb = self.find_control_block()
        if cb is None:
            return None
        max_up, max_down = struct.unpack("<2I", self.uc.mem_read(cb + 16, 8))
        if channel >= max_down or max_up > 16 or max_down > 16:
            return None
        return cb + 24 + (max_up + channel) * 24

    def read_up(self, channel: int = 0) -> bytes:
        """Read and consume all available bytes from RTT Up buffer (firmware -> host)."""
        desc = self._up_desc_addr(channel)
        if desc is None:
            return b""
        _, buf_ptr, buf_size, wr_off, rd_off, _ = struct.unpack("<6I", self.uc.mem_read(desc, 24))
        if buf_ptr == 0 or buf_size == 0 or buf_size > 0x10000 or wr_off == rd_off:
            return b""
        if wr_off >= buf_size or rd_off >= buf_size:
            return b""

        if wr_off > rd_off:
            out = bytes(self.uc.mem_read(buf_ptr + rd_off, wr_off - rd_off))
        else:
            part1 = bytes(self.uc.mem_read(buf_ptr + rd_off, buf_size - rd_off))
            part2 = bytes(self.uc.mem_read(buf_ptr, wr_off)) if wr_off > 0 else b""
            out = part1 + part2

        # Advance RdOff
        self.uc.mem_write(desc + 16, struct.pack("<I", wr_off))
        return self._strip_terminal_switches(out)

    @staticmethod
    def _strip_terminal_switches(data: bytes) -> bytes:
        """Strip SEGGER RTT virtual terminal switch sequences (0xFF <term_id>)."""
        if 0xFF not in data:
            return data
        out = bytearray()
        i = 0
        n = len(data)
        while i < n:
            if data[i] == 0xFF and i + 1 < n:
                i += 2
            else:
                out.append(data[i])
                i += 1
        return bytes(out)

    def write_down(self, data: bytes, channel: int = 0) -> int:
        """Write bytes into RTT Down buffer (host -> firmware console)."""
        desc = self._down_desc_addr(channel)
        if desc is None:
            return 0
        _, buf_ptr, buf_size, wr_off, rd_off, _ = struct.unpack("<6I", self.uc.mem_read(desc, 24))
        if buf_ptr == 0 or buf_size == 0 or buf_size > 0x10000:
            return 0
        written = 0
        for b in data:
            nxt = (wr_off + 1) % buf_size
            if nxt == rd_off:
                break
            self.uc.mem_write(buf_ptr + wr_off, bytes([b]))
            wr_off = nxt
            written += 1
        self.uc.mem_write(desc + 12, struct.pack("<I", wr_off))
        return written
