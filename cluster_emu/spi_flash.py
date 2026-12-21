"""Virtual W25Q64 (8MB) SPI NOR Flash for ACM32F403 DIS emulator (NVDATA + OTA staging)."""
from __future__ import annotations

from typing import Optional


class VirtualSpiFlash:
    """Emulates a Winbond W25Q64JV (JEDEC ID 0xEF 0x40 0x17, 8MB, 4KB sectors)."""

    SIZE = 8 * 1024 * 1024  # 8 MB (64 Mbit)
    JEDEC_ID = bytes([0xEF, 0x40, 0x17])

    @staticmethod
    def _build_sfdp() -> bytes:
        """Build a valid JEDEC JESD216 SFDP table for an 8MB (64Mbit), 4KB-sector NOR Flash."""
        import struct
        buf = bytearray(b"\xFF" * 128)
        # SFDP Header (8 bytes @ 0x00): 'SFDP', minor=0, major=1, nph=0 (1 table), unused=0xFF
        buf[0:8] = bytes([0x53, 0x46, 0x44, 0x50, 0x00, 0x01, 0x00, 0xFF])
        # Parameter Header 0 (8 bytes @ 0x08): ID=0x00, minor=0, major=1, len=9 DWORDs, ptr=0x000030, ID_MSB=0xFF
        buf[8:16] = bytes([0x00, 0x00, 0x01, 0x09, 0x30, 0x00, 0x00, 0xFF])
        # Basic Flash Parameter Table (9 DWORDs @ 0x30)
        # DW1: 4KB erase supported (01), write granularity >=64B (1<<2), volatile SR (0), 4KB erase opcode 0x20 (bits 15:8), 3-byte addr only (bits 18:17=00)
        dw1 = 0xE520F1FF  # Standard W25Q64JV DW1 (0xFF? wait: bits1:0=01, bit2=1, bits15:8=0x20, bits18:17=00)
        dw1 = (0x01) | (1 << 2) | (0x20 << 8) | (0x00 << 17) | (0xFF << 24)
        # DW2: Flash memory density in bits minus 1: 8MB = 64Mbit = 0x04000000 bits -> 0x03FFFFFF
        dw2 = (8 * 1024 * 1024 * 8) - 1
        dw3 = 0x44EB086B
        dw4 = 0x083B42BB
        dw5 = 0xFFFFFFEE
        dw6 = 0xFF00FFFF
        dw7 = 0xFF00FFFF
        # DW8: Erase Type 1 size = 2^12 (4096B -> 0x0C), opcode = 0x20; Erase Type 2 = 2^16 (64KB -> 0x10), opcode = 0xD8
        dw8 = 0xD810200C
        dw9 = 0x0000520F  # Erase Type 3 = 32KB (0x0F), opcode 0x52
        struct.pack_into("<9I", buf, 0x30, dw1, dw2, dw3, dw4, dw5, dw6, dw7, dw8, dw9)
        return bytes(buf)

    def __init__(self) -> None:
        self.mem = bytearray(b"\xFF" * self.SIZE)
        self.sfdp = self._build_sfdp()
        self.write_enable = False
        self.cs_active = False
        self._rx_cmd: bytearray = bytearray()
        self._tx_queue: bytearray = bytearray()
        self.ota_writes: int = 0
        self.ota_magic_seen: bool = False
        self.read_count: int = 0
        self.write_count: int = 0

    def cs_assert(self) -> None:
        self.cs_active = True
        self._rx_cmd.clear()
        self._tx_queue.clear()

    def cs_deassert(self) -> None:
        if self.cs_active and len(self._rx_cmd) > 0:
            self._finish_transaction()
        self.cs_active = False
        self._rx_cmd.clear()
        self._tx_queue.clear()

    def transfer_byte(self, tx: int) -> int:
        """Process one full-duplex SPI byte while CS is asserted."""
        if not self.cs_active:
            self.cs_assert()
        tx &= 0xFF
        self._rx_cmd.append(tx)
        n = len(self._rx_cmd)
        cmd = self._rx_cmd[0]

        if cmd == 0x9F:  # JEDEC ID
            if n == 1:
                return 0xFF
            idx = n - 2
            return self.JEDEC_ID[idx] if idx < 3 else 0xFF
        elif cmd == 0x05:  # Read Status Register 1
            if n == 1:
                return 0xFF
            return 0x02 if self.write_enable else 0x00  # WIP=0, WEL
        elif cmd == 0x35:  # Read Status Register 2
            return 0x00 if n > 1 else 0xFF
        elif cmd == 0x06:  # Write Enable
            self.write_enable = True
            return 0xFF
        elif cmd == 0x04:  # Write Disable
            self.write_enable = False
            return 0xFF
        elif cmd == 0x03:  # Read Data (3-byte addr)
            if n <= 4:
                return 0xFF
            addr = ((self._rx_cmd[1] << 16) | (self._rx_cmd[2] << 8) | self._rx_cmd[3]) + (n - 5)
            self.read_count += 1
            return self.mem[addr % self.SIZE]
        elif cmd == 0x5A:  # Read SFDP (3-byte addr + 1 dummy byte)
            if n <= 5:
                return 0xFF
            addr = ((self._rx_cmd[1] << 16) | (self._rx_cmd[2] << 8) | self._rx_cmd[3]) + (n - 6)
            return self.sfdp[addr] if addr < len(self.sfdp) else 0xFF
        elif cmd == 0x0B:  # Fast Read (3-byte addr + 1 dummy)
            if n <= 5:
                return 0xFF
            addr = ((self._rx_cmd[1] << 16) | (self._rx_cmd[2] << 8) | self._rx_cmd[3]) + (n - 6)
            return self.mem[addr % self.SIZE]
        elif cmd == 0x02:  # Page Program (3-byte addr + data)
            if n > 4 and self.write_enable:
                base = (self._rx_cmd[1] << 16) | (self._rx_cmd[2] << 8) | self._rx_cmd[3]
                page_base = base & ~0xFF
                off = (base + (n - 5)) & 0xFF
                addr = (page_base + off) % self.SIZE
                self.mem[addr] &= tx
                self.write_count += 1
                if addr < 0x80000:
                    self.ota_writes += 1
            return 0xFF
        elif cmd == 0x20:  # Sector Erase (4KB)
            if n == 4 and self.write_enable:
                addr = ((self._rx_cmd[1] << 16) | (self._rx_cmd[2] << 8) | self._rx_cmd[3]) & ~0xFFF
                if addr + 0x1000 <= self.SIZE:
                    self.mem[addr:addr + 0x1000] = b"\xFF" * 0x1000
                self.write_enable = False
            return 0xFF
        elif cmd == 0xD8:  # 64KB Block Erase
            if n == 4 and self.write_enable:
                addr = ((self._rx_cmd[1] << 16) | (self._rx_cmd[2] << 8) | self._rx_cmd[3]) & ~0xFFFF
                if addr + 0x10000 <= self.SIZE:
                    self.mem[addr:addr + 0x10000] = b"\xFF" * 0x10000
                self.write_enable = False
            return 0xFF
        elif cmd == 0xAB:  # Release Power-Down / Device ID
            return 0x16 if n == 5 else 0xFF
        elif cmd in (0x66, 0x99):  # Enable Reset / Reset
            return 0xFF
        return 0xFF

    def _finish_transaction(self) -> None:
        cmd = self._rx_cmd[0]
        if cmd == 0x02:
            self.write_enable = False
            # Check if OTA commit magic was written near 0x7F000
            if bytes.fromhex("564355404e494e45424f544032303233") in self.mem[0x7F000:0x80000]:
                self.ota_magic_seen = True

    def get_ota_staging(self, length: int = 0x80000) -> bytes:
        return bytes(self.mem[:length])
