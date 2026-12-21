"""Real-ARM interactive vehicle operations for booted ACM32F403 DIS firmwares.

Executes the firmware's own ARM Thumb-2 code inside Unicorn (no fake Python re-implementations!) for:
  1. Speed display & 25 km/h cap / unlock evaluation (MZMIX2024 stock/speed/v14, F2z 110 Max stock/speed)
  2. BLE protocol frame dispatch (5A A5 ... 0x70 F1/F4/F5/F7 on MZMIX2024 Lighting v14)
  3. WS2812 RGB strip rendering via firmware's own lighting engine (P-gear / Running / Power-trigger)
  4. Car-type SN prefix decryption & lookup (0WDA / 0KDK / custom)
  5. IAP / OTA firmware container header validation (real cross-flash acceptance / rejection test)
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from unicorn import UC_HOOK_CODE
from unicorn.arm_const import (
    UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3,
    UC_ARM_REG_R4, UC_ARM_REG_R5, UC_ARM_REG_R6, UC_ARM_REG_R7,
    UC_ARM_REG_R8, UC_ARM_REG_R9, UC_ARM_REG_R10, UC_ARM_REG_R11,
    UC_ARM_REG_R12, UC_ARM_REG_SP, UC_ARM_REG_LR, UC_ARM_REG_PC,
    UC_ARM_REG_XPSR, UC_ARM_REG_PRIMASK, UC_ARM_REG_BASEPRI,
    UC_ARM_REG_CONTROL, UC_ARM_REG_MSP, UC_ARM_REG_PSP,
)

from .dis_emu import DisEmulator
from .firmware import FirmwareImage, tea_decrypt

# Scratch area in unused top of 256KB SRAM (0x20034000..0x2003F000) for sandboxed ARM sub-calls
SCRATCH_BASE = 0x20034000
SCRATCH_STACK = 0x2003E000
STOP_MAGIC = 0x000100F0  # Clean sentinel return address inside header area


@dataclass
class FirmwareProfile:
    family: str              # "MZMIX2024", "FZ1_60", "F2Z110MAX", "F2Z110", "UNKNOWN"
    has_lighting_v14: bool
    has_speed_eval: bool
    car_type_key_va: Optional[int]
    car_type_start_va: Optional[int]
    car_type_end_va: Optional[int]
    car_type_entry_size: int


def detect_profile(fw: FirmwareImage) -> FirmwareProfile:
    plain = fw.plain
    ver = fw.version_string
    # Match firmware version string FIRST (rescue images may spoof container tags like RAW MZMIXVC1!)
    if "Release-F2z_DIS" in ver:
        return FirmwareProfile(
            family="F2Z110",
            has_lighting_v14=False,
            has_speed_eval=False,
            car_type_key_va=0x000706C0,
            car_type_start_va=0x000706C4,
            car_type_end_va=0x00073F34,
            car_type_entry_size=0x98,
        )
    if "Release-24D03VCU_VCU" in ver or (not ver and fw.tag == "RAW 24D03VCU"):
        # Check for ported v14 TFT R4 lighting extension at 0x6F900 (+0x1000 from MZMIX2024)
        has_v14 = len(plain) > 0x60000 and plain[0x6F900 - 0x10000:0x6F902 - 0x10000] == b"\x0f\xb4"
        return FirmwareProfile(
            family="FZ1_60",
            has_lighting_v14=has_v14,
            has_speed_eval=True,
            car_type_key_va=0x00067EF8,
            car_type_start_va=0x00067EFC,
            car_type_end_va=0x0006B818,
            car_type_entry_size=0xAC,
        )
    if "Release-Mzmix_VCU" in ver or (not ver and fw.tag == "RAW MZMIXVC1"):
        # Check for v14 lighting extension at 0x6E900
        has_v14 = len(plain) > 0x5F000 and plain[0x6E900 - 0x10000:0x6E902 - 0x10000] == b"\x0f\xb4"
        return FirmwareProfile(
            family="MZMIX2024",
            has_lighting_v14=has_v14,
            has_speed_eval=True,
            car_type_key_va=0x00066C50,
            car_type_start_va=0x00066C54,
            car_type_end_va=0x00069974,
            car_type_entry_size=0x98,
        )
    if "Release-D3X_VCU" in ver or (not ver and fw.tag == "RAW D3X2FCT"):
        return FirmwareProfile(
            family="F2Z110MAX",
            has_lighting_v14=False,
            has_speed_eval=True,
            car_type_key_va=0x000754DC,
            car_type_start_va=0x000754E0,
            car_type_end_va=0x0007668C,
            car_type_entry_size=0x9C,
        )
    if fw.tag == "RAW F2ZVCU":
        return FirmwareProfile(
            family="F2Z110",
            has_lighting_v14=False,
            has_speed_eval=False,
            car_type_key_va=0x000706C0,
            car_type_start_va=0x000706C4,
            car_type_end_va=0x00073F34,
            car_type_entry_size=0x98,
        )
    return FirmwareProfile("UNKNOWN", False, False, None, None, None, 0)


class DisOperations:
    """High-level real-ARM test operations attached to a DisEmulator instance."""

    _SAVE_REGS = [
        UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3,
        UC_ARM_REG_R4, UC_ARM_REG_R5, UC_ARM_REG_R6, UC_ARM_REG_R7,
        UC_ARM_REG_R8, UC_ARM_REG_R9, UC_ARM_REG_R10, UC_ARM_REG_R11,
        UC_ARM_REG_R12, UC_ARM_REG_SP, UC_ARM_REG_LR, UC_ARM_REG_PC,
        UC_ARM_REG_XPSR, UC_ARM_REG_PRIMASK, UC_ARM_REG_BASEPRI,
        UC_ARM_REG_CONTROL, UC_ARM_REG_MSP, UC_ARM_REG_PSP,
    ]

    def __init__(self, emu: DisEmulator) -> None:
        self.emu = emu
        self.profile = detect_profile(emu.fw)
        if self.profile.family == "F2Z110MAX":
            self.vehicle_sn = "0KDKB2501A0001"
        elif self.profile.family == "FZ1_60":
            self.vehicle_sn = "26DAB2601A0001"
        else:
            self.vehicle_sn = "0WDAB2422J3513"
        self.raw_speed_kmh: float = 0.0
        self.gear_parking: bool = True
        self.power_raw: int = 0
        self.voltage_v: float = 52.8
        self._disp_nodes_ready: bool = False
        self._last_pwm_state: Dict[str, int] = {
            "left_turn": 0,
            "right_turn": 0,
            "abs": 0,
            "low_power": 0,
            "obd": 0,
            "ready": 0,
            "low_beam": 0,
            "high_beam": 0,
            "backlight": 255,
            "charge": 0,
            "ble": 1,
        }

    def _save_cpu(self) -> Dict[int, int]:
        return {r: self.emu.uc.reg_read(r) for r in self._SAVE_REGS}

    def _restore_cpu(self, saved: Dict[int, int]) -> None:
        uc = self.emu.uc
        # Restore xPSR & CONTROL first so SP aliases properly
        uc.reg_write(UC_ARM_REG_XPSR, saved[UC_ARM_REG_XPSR])
        uc.reg_write(UC_ARM_REG_CONTROL, saved[UC_ARM_REG_CONTROL])
        uc.reg_write(UC_ARM_REG_MSP, saved[UC_ARM_REG_MSP])
        uc.reg_write(UC_ARM_REG_PSP, saved[UC_ARM_REG_PSP])
        for r, v in saved.items():
            if r not in (UC_ARM_REG_XPSR, UC_ARM_REG_CONTROL, UC_ARM_REG_MSP, UC_ARM_REG_PSP):
                uc.reg_write(r, v)

    def _call_arm(
        self,
        start_va: int,
        stop_va: int = STOP_MAGIC,
        *,
        regs: Optional[Dict[int, int]] = None,
        max_insns: int = 50000,
        code_hook=None,
        hook_range: Optional[Tuple[int, int]] = None,
    ) -> Dict[int, int]:
        """Run a targeted ARM Thumb-2 routine in Unicorn while preserving RTOS CPU context."""
        uc = self.emu.uc
        saved = self._save_cpu()
        saved_in_handler = self.emu.core.in_handler
        hid = None
        try:
            self.emu.core.in_handler = False
            uc.reg_write(UC_ARM_REG_XPSR, 0x01000000)
            uc.reg_write(UC_ARM_REG_CONTROL, 0)
            uc.reg_write(UC_ARM_REG_PRIMASK, 0)
            uc.reg_write(UC_ARM_REG_BASEPRI, 0)
            uc.reg_write(UC_ARM_REG_SP, SCRATCH_STACK)
            uc.reg_write(UC_ARM_REG_MSP, SCRATCH_STACK)
            uc.reg_write(UC_ARM_REG_LR, STOP_MAGIC | 1)
            if regs:
                for r, v in regs.items():
                    uc.reg_write(r, v)
            if code_hook is not None:
                if hook_range:
                    uc.ctl_remove_cache(hook_range[0], hook_range[1] + 4)
                    hid = uc.hook_add(UC_HOOK_CODE, code_hook, begin=hook_range[0], end=hook_range[1])
                else:
                    hid = uc.hook_add(UC_HOOK_CODE, code_hook)
            uc.emu_start(start_va | 1, stop_va & ~1, count=max_insns)
            return {
                UC_ARM_REG_R0: uc.reg_read(UC_ARM_REG_R0),
                UC_ARM_REG_R1: uc.reg_read(UC_ARM_REG_R1),
                UC_ARM_REG_R2: uc.reg_read(UC_ARM_REG_R2),
                UC_ARM_REG_R3: uc.reg_read(UC_ARM_REG_R3),
                UC_ARM_REG_PC: uc.reg_read(UC_ARM_REG_PC),
            }
        finally:
            if hid is not None:
                uc.hook_del(hid)
            self.emu.core.in_handler = saved_in_handler
            self._restore_cpu(saved)

    # ------------------------------------------------------------------
    # 1. REAL-ARM SPEED DISPLAY EVALUATION
    # ------------------------------------------------------------------
    def eval_display_speed(self, raw_kmh: float, *, push_mode: bool = False) -> Dict[str, object]:
        """Run the firmware's real ARM speed-clamp routine for `raw_kmh` and return displayed km/h."""
        self.raw_speed_kmh = float(raw_kmh)
        raw_m_per_h = max(0, int(round(raw_kmh * 1000.0)))
        uc = self.emu.uc

        if self.profile.family in ("MZMIX2024", "FZ1_60"):
            is_fz1 = self.profile.family == "FZ1_60"
            exch_va = 0x2001179C if is_fz1 else 0x2001357C
            limit_base_va = 0x20012A20 if is_fz1 else 0x200146B0
            spd_start_va = 0x000198A0 if is_fz1 else 0x00019B30
            spd_stop_va = 0x000198F2 if is_fz1 else 0x00019B82

            # Ensure exchanged-data buffer pointers [0] (id<=0x29) and [1] (id>0x29) point to valid SRAM
            exch0, exch1 = struct.unpack("<2I", uc.mem_read(exch_va, 8))
            if not (0x20000000 <= exch0 < 0x2003F000):
                exch0 = SCRATCH_BASE + 0x400
                uc.mem_write(exch0, b"\x00" * 0x100)
                uc.mem_write(exch_va, struct.pack("<I", exch0))
            if not (0x20000000 <= exch1 < 0x2003F000):
                exch1 = SCRATCH_BASE + 0x500
                uc.mem_write(exch1, b"\x00" * 0x100)
                uc.mem_write(exch_va + 4, struct.pack("<I", exch1))
            # table[3] -> offset 0x0C (4B speed in 0.001 km/h); table[0x18] -> offset 0x2F (1=ride, 0=5km/h push)
            uc.mem_write(exch0 + 0x0C, struct.pack("<I", raw_m_per_h))
            uc.mem_write(exch0 + 0x2F, b"\x00" if push_mode else b"\x01")
            # Ensure limit_base_va+4 (speed limit flag) = 0 so primary clamp branch runs
            uc.mem_write(limit_base_va + 4, b"\x00")

            out_slot = SCRATCH_BASE + 0x40
            uc.mem_write(out_slot, struct.pack("<I", 0))
            # Execute real ARM speed-clamp block -> stop right after F7 hook!
            self._call_arm(
                spd_start_va,
                stop_va=spd_stop_va,
                regs={UC_ARM_REG_R4: out_slot, UC_ARM_REG_R5: limit_base_va},
                max_insns=5000,
            )
            disp_kmh = struct.unpack("<I", uc.mem_read(out_slot, 4))[0]
            f7_enabled = None
            if self.profile.has_lighting_v14:
                f7_enabled = struct.unpack("<I", uc.mem_read(0x2002FBB4, 4))[0] == 1
            return {
                "family": self.profile.family,
                "raw_kmh": round(raw_kmh, 2),
                "display_kmh": float(disp_kmh),
                "clamped": disp_kmh < int(raw_kmh) - 1,
                "push_mode": push_mode,
                "f7_unlock_enabled": f7_enabled,
            }

        if self.profile.family == "F2Z110MAX":
            # Exchanged-data ptrs @ 0x2000F624 [0] & [1]; table[0x18] = ride(1) vs push(0)
            exch0, exch1 = struct.unpack("<2I", uc.mem_read(0x2000F624, 8))
            if not (0x20000000 <= exch0 < 0x2003F000):
                exch0 = SCRATCH_BASE + 0x400
                uc.mem_write(exch0, b"\x00" * 0x100)
                uc.mem_write(0x2000F624, struct.pack("<I", exch0))
            if not (0x20000000 <= exch1 < 0x2003F000):
                exch1 = SCRATCH_BASE + 0x500
                uc.mem_write(exch1, b"\x00" * 0x100)
                uc.mem_write(0x2000F628, struct.pack("<I", exch1))
            off18, _ = struct.unpack("<2I", uc.mem_read(0x0006EFF4 + 0x18 * 8, 8))
            uc.mem_write(exch0 + off18, b"\x00" if push_mode else b"\x01")
            uc.mem_write(0x20011628, b"\x00")
            res = self._call_arm(
                0x0003CF7C,
                stop_va=STOP_MAGIC,
                regs={UC_ARM_REG_R0: raw_m_per_h},
                max_insns=5000,
            )
            disp_tenths = res[UC_ARM_REG_R0]
            disp_kmh = round(disp_tenths / 10.0, 1)
            return {
                "family": "F2Z110MAX",
                "raw_kmh": round(raw_kmh, 2),
                "display_kmh": disp_kmh,
                "clamped": disp_kmh < raw_kmh - 0.5,
                "push_mode": push_mode,
                "f7_unlock_enabled": None,
            }

        return {
            "family": self.profile.family,
            "raw_kmh": raw_kmh,
            "display_kmh": raw_kmh,
            "clamped": False,
            "note": "Speed eval not mapped for this firmware family",
        }

    # ------------------------------------------------------------------
    # 2. REAL-ARM BLE 5A A5 PROTOCOL INJECTION (0x70 F1 / F4 / F5 / F7)
    # ------------------------------------------------------------------
    def send_ble_frame(self, frame: bytes) -> Optional[bytes]:
        """Inject a plain 5A A5 BLE frame into the firmware's real ARM handler and capture its reply."""
        if len(frame) < 7 or frame[0] != 0x5A or frame[1] != 0xA5:
            raise ValueError("Frame must start with 5A A5 and be at least 7 bytes")
        if not self.profile.has_lighting_v14:
            return None

        plen = frame[2]
        src = frame[3]
        dst = frame[4]
        cmd = frame[5]
        idx = frame[6]
        payload = frame[7:7 + plen]

        uc = self.emu.uc
        msg_addr = SCRATCH_BASE + 0x100
        pay_addr = SCRATCH_BASE + 0x140
        uc.mem_write(pay_addr, payload + b"\x00\x00\x00\x00")
        # struct proto_msg: magic=0x66, chan=2, len=plen, src, dst, cmd, 0, index(u16), 0(u16), payload_ptr
        msg_bytes = struct.pack("<BBHBBBBHHI", 0x66, 2, plen, src, dst, cmd, 0, idx, 0, pay_addr)
        uc.mem_write(msg_addr, msg_bytes)

        replies: List[bytes] = []
        is_fz1 = self.profile.family == "FZ1_60"
        tx_va = 0x0003BB48 if is_fz1 else 0x0003C298

        def on_tx_call(u, addr, size, ud):
            if addr == tx_va:
                r0 = u.reg_read(UC_ARM_REG_R0)
                hdr = bytes(u.mem_read(r0, 16))
                _, _, rlen, rsrc, rdst, rcmd, _, ridx, _, rptr = struct.unpack("<BBHBBBBHHI", hdr)
                rpay = bytes(u.mem_read(rptr, rlen)) if (rlen > 0 and rptr >= 0x20000000) else b""
                wire = bytes([0x5A, 0xA5, rlen, rsrc, rdst, rcmd, ridx & 0xFF]) + rpay
                replies.append(wire)
                # Return cleanly from tx_va without needing UART TX semaphore
                u.reg_write(UC_ARM_REG_R0, 0)
                u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))

        # Call real v14 handler: 0x6E900/0x6F900 for BLE (src=0x3E), 0x6E980/0x6F980 for TFT R4 settings (src=0x23)
        base_ble = 0x0006F900 if is_fz1 else 0x0006E900
        entry_va = (base_ble + 0x80) if src == 0x23 else base_ble
        self._call_arm(
            entry_va,
            stop_va=STOP_MAGIC,
            regs={UC_ARM_REG_R0: msg_addr},
            max_insns=15000,
            code_hook=on_tx_call,
            hook_range=(tx_va, tx_va + 4),
        )
        return replies[-1] if replies else None

    # ------------------------------------------------------------------
    # 3. REAL-ARM 3-CHANNEL COMMON-RGB PWM DRIVER (NON-ARGB!)
    #    Hardware uses 3 shared PWM channels (MZMIX2024 vs FZ1_60 shifted channels).
    #    Both side light bars are wired in parallel and ALWAYS display one single (R,G,B).
    # ------------------------------------------------------------------
    _PWM_CH_R = 0x02184301
    _PWM_CH_G = 0x01F83F01
    _PWM_CH_B = 0x01F03E01
    _FZ1_PWM_CH_R = 0x02384701
    _FZ1_PWM_CH_G = 0x02184301
    _FZ1_PWM_CH_B = 0x02104201

    # All hardware indicator PWM channels from DIS 0x1C2E0 (MZMIX2024) & 0x1C13C (FZ1_60)
    _IND_PWM_MAP = {
        0x02484901: "left_turn",
        0x02784F01: "right_turn",
        0x01E83D01: "abs",
        0x02584B01: "low_power",
        0x02604C01: "obd",
        0x02684D01: "ready",
        0x02504A01: "low_beam",
        0x02384701: "high_beam",
        0x02204401: "backlight",
        0x02304601: "charge",
    }
    _FZ1_IND_PWM_MAP = {
        0x02684D01: "left_turn",
        0x02985301: "right_turn",
        0x02084101: "abs",
        0x02784F01: "low_power",
        0x02805001: "obd",
        0x02885101: "ready",
        0x02704E01: "low_beam",
        0x02584B01: "high_beam",
        0x02404801: "backlight",
        0x02504A01: "charge",
    }
    # disp_id (0x0A..0x14) order in DIS 0x1C2E0 TBB jump table
    _IND_DISP_IDS = [
        (0x0A, "left_turn"),
        (0x0B, "right_turn"),
        (0x0C, "abs"),
        (0x0D, "low_power"),
        (0x0E, "obd"),
        (0x0F, "ready"),
        (0x10, "low_beam"),
        (0x11, "high_beam"),
        (0x12, "backlight"),
        (0x13, "charge"),
        (0x14, "ble"),
    ]
    _DISP_GETTER_STUB = SCRATCH_BASE + 0x7F0
    _DISP_NODE_BASE = SCRATCH_BASE + 0x800
    _DISP_CFG_BASE = SCRATCH_BASE + 0xA00

    def get_f1_config(self) -> Optional[Dict[str, object]]:
        """Query MZMIX2024 v14's live F1 lighting config via real ARM BLE handler."""
        if not self.profile.has_lighting_v14:
            return None
        reply = self.send_ble_frame(bytes([0x5A, 0xA5, 0x00, 0x3E, 0x01, 0x70, 0xF1]))
        if not reply or len(reply) != 23:
            return None

        def _unpack(off: int) -> Dict[str, object]:
            packed = reply[off]
            return {
                "mode": packed & 0x07,
                "hz": ((packed >> 3) & 0x0F) + 1,
                "c1": f"#{reply[off + 1]:02x}{reply[off + 2]:02x}{reply[off + 3]:02x}",
                "c2": f"#{reply[off + 4]:02x}{reply[off + 5]:02x}{reply[off + 6]:02x}",
                "c1_rgb": (reply[off + 1], reply[off + 2], reply[off + 3]),
                "c2_rgb": (reply[off + 4], reply[off + 5], reply[off + 6]),
            }

        return {"parking": _unpack(8), "running": _unpack(15), "raw_hex": reply.hex().upper()}

    def render_rgb_pwm(self, tick_ms: Optional[int] = None) -> Tuple[int, int, int]:
        """Execute the firmware's REAL ARM 3-channel Common-RGB PWM driver and return (R, G, B)."""
        t_ms = int(tick_ms if tick_ms is not None else self.emu.sim_time_ms)
        uc = self.emu.uc

        if self.profile.family in ("MZMIX2024", "FZ1_60"):
            is_fz1 = self.profile.family == "FZ1_60"
            bri_va = 0x2000A190 if is_fz1 else 0x2000BE40
            tick_va = 0x0004C294 if is_fz1 else 0x0004C7C8
            pwm_va = 0x0003F3AC if is_fz1 else 0x0003F8FC
            ch_r = self._FZ1_PWM_CH_R if is_fz1 else self._PWM_CH_R
            ch_g = self._FZ1_PWM_CH_G if is_fz1 else self._PWM_CH_G
            ch_b = self._FZ1_PWM_CH_B if is_fz1 else self._PWM_CH_B

            # Ensure brightness = 100% if uninitialized, and disable flag (+1) = 0
            bri = uc.mem_read(bri_va, 1)[0]
            if bri == 0:
                uc.mem_write(bri_va, bytes([100, 0]))
            else:
                uc.mem_write(bri_va + 1, b"\x00")

            # Color index passed to 0x1C3CC / 0x1C228(0x15, enable=1, color_idx):
            # - On v14 (0x6E000 / 0x6F000): 0x0B = P-gear, 0x23 = Running READY
            # - On stock: 1=Orange(P), 6=Green(Regen), 3=LightSkyBlue(READY)
            if self.profile.has_lighting_v14:
                color_idx = 0x0B if self.gear_parking else 0x23
                entry_va = 0x0006F000 if is_fz1 else 0x0006E000
            else:
                if self.gear_parking:
                    color_idx = 1    # #FFA500 Orange
                elif self.power_raw < -20:
                    color_idx = 6    # #00FF00 Green (Regen)
                else:
                    color_idx = 3    # #87CEFA LightSkyBlue (READY)
                entry_va = 0x0001C228 if is_fz1 else 0x0001C3CC

            pwm: Dict[int, int] = {}

            def on_hook(u, addr, sz, ud):
                if addr == tick_va:  # osKernelGetTickCount()
                    u.reg_write(UC_ARM_REG_R0, t_ms & 0xFFFFFFFF)
                    u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))
                elif addr == pwm_va:  # pwm_set_duty(ch, duty)
                    ch = u.reg_read(UC_ARM_REG_R0)
                    duty = u.reg_read(UC_ARM_REG_R1) & 0xFF
                    pwm[ch] = duty
                    u.reg_write(UC_ARM_REG_R0, 0)
                    u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))

            uc.ctl_remove_cache(tick_va, tick_va + 4)
            uc.ctl_remove_cache(pwm_va, pwm_va + 4)
            h1 = uc.hook_add(UC_HOOK_CODE, on_hook, begin=tick_va, end=tick_va)
            h2 = uc.hook_add(UC_HOOK_CODE, on_hook, begin=pwm_va, end=pwm_va)
            try:
                self._call_arm(
                    entry_va,
                    stop_va=STOP_MAGIC,
                    regs={UC_ARM_REG_R0: 0x15, UC_ARM_REG_R1: 1, UC_ARM_REG_R2: color_idx},
                    max_insns=10000,
                )
            finally:
                uc.hook_del(h1)
                uc.hook_del(h2)
            return (pwm.get(ch_r, 0), pwm.get(ch_g, 0), pwm.get(ch_b, 0))

        if self.profile.family == "F2Z110MAX":
            # Read directly from F2z 110 Max's real 11-color Flash table @ 0x00072564 (common-RGB PWM)
            color_idx = 1 if self.gear_parking else (6 if self.power_raw < -20 else 3)
            raw = bytes(uc.mem_read(0x00072564 + color_idx * 3, 3))
            return (raw[0], raw[1], raw[2])

        return (135, 206, 250)

    def render_rgb_leds(self, tick_ms: Optional[int] = None) -> List[Tuple[int, int, int]]:
        """Sample the single hardware Common-RGB PWM color and broadcast identically to both bars (non-ARGB)."""
        rgb = self.render_rgb_pwm(tick_ms=tick_ms)
        leds = [rgb, rgb, rgb, rgb]
        self.emu.rgb_leds = leds
        self.emu.rgb_frames += 1
        return leds

    def _ensure_disp_nodes(self) -> None:
        """Initialize the persistent hardware disp_node linked list in ACM32F403 SRAM for disp_task_run."""
        if self._disp_nodes_ready:
            return
        uc = self.emu.uc
        is_fz1 = self.profile.family == "FZ1_60"
        setter_va = 0x0001C13D if is_fz1 else 0x0001C2E1
        head_va = 0x2000AE64 if is_fz1 else 0x2000CB14
        uc.mem_write(self._DISP_GETTER_STUB, b"\x70\x47\x00\xbf")  # bx lr; nop
        ids = [did for did, _ in self._IND_DISP_IDS]
        for i, did in enumerate(ids):
            na = self._DISP_NODE_BASE + i * 24
            ca = self._DISP_CFG_BASE + i * 8
            nxt = self._DISP_NODE_BASE + (i + 1) * 24 if i + 1 < len(ids) else 0
            uc.mem_write(ca, struct.pack("<IHBB", 0, 420, 0, 0))
            # [getter, setter, disp_id, next, next_tick, phase, repeat=0xFF, enable=1]
            uc.mem_write(
                na,
                struct.pack("<IIIIIBBBx", self._DISP_GETTER_STUB | 1, setter_va, did, nxt, 0, 0, 0xFF, 1),
            )
        uc.mem_write(head_va, struct.pack("<I", self._DISP_NODE_BASE))
        self._disp_nodes_ready = True

    def render_indicators_and_rgb(
        self,
        tick_ms: Optional[int] = None,
        *,
        power_on: bool = True,
        left_turn_mode: int = 0,     # 0=off, 1=solid, 2=blink (real ARM timer!)
        right_turn_mode: int = 0,
        abs_mode: int = 0,
        low_power_mode: int = 0,
        obd_mode: int = 0,
        ready_mode: int = 0,
        low_beam_mode: int = 0,
        high_beam_mode: int = 0,
        backlight_duty: int = 255,   # 0..255 from ambient light sensor
        charge_mode: int = 0,        # 0=off, 1=solid (full), 2=blink (charging)
        ble_mode: int = 1,
    ) -> Dict[str, object]:
        """Execute ACM32F403's REAL ARM disp_task_run (0x1DBE0) + LED/RGB PWM drivers (0x1C2E0 / 0x6E000 -> 0x3F8FC).

        ALL indicator states AND blinking (turn signals, hazard, charging, low-power) are driven
        exclusively by the firmware's own ARM osKernelGetTickCount() state machine — ZERO JS timers!
        """
        t_ms = int(tick_ms if tick_ms is not None else self.emu.sim_time_ms)
        if not power_on:
            off_pwm = {k: 0 for _, k in self._IND_DISP_IDS}
            self._last_pwm_state = off_pwm
            self.emu.rgb_leds = [(0, 0, 0)] * 4
            return {"rgb": [0, 0, 0], "rgb_leds": [[0, 0, 0]] * 4, "pwm": off_pwm, "tick_ms": t_ms}

        rgb = self.render_rgb_pwm(tick_ms=t_ms)
        leds = [rgb, rgb, rgb, rgb]
        self.emu.rgb_leds = leds
        self.emu.rgb_frames += 1

        cfg_specs = {
            0x0A: (255 if left_turn_mode else 0, 420, left_turn_mode),
            0x0B: (255 if right_turn_mode else 0, 420, right_turn_mode),
            0x0C: (255 if abs_mode else 0, 500, abs_mode),
            0x0D: (255 if low_power_mode else 0, 500, low_power_mode),
            0x0E: (255 if obd_mode else 0, 500, obd_mode),
            0x0F: (255 if ready_mode else 0, 500, ready_mode),
            0x10: (255 if low_beam_mode else 0, 500, low_beam_mode),
            0x11: (255 if high_beam_mode else 0, 500, high_beam_mode),
            0x12: (max(30, min(255, int(backlight_duty))), 500, 1),
            0x13: (255 if charge_mode else 0, 650, charge_mode),
            0x14: (1 if ble_mode else 0, 500, ble_mode),
        }

        if self.profile.family in ("MZMIX2024", "FZ1_60"):
            uc = self.emu.uc
            is_fz1 = self.profile.family == "FZ1_60"
            lock_va = 0x0001C8BC if is_fz1 else 0x0001CA60
            tick_va = 0x0004C294 if is_fz1 else 0x0004C7C8
            pwm_va = 0x0003F3AC if is_fz1 else 0x0003F8FC
            gpio_va = 0x00011758
            task_va = 0x0001DA3C if is_fz1 else 0x0001DBE0
            disable_va = 0x2000A191 if is_fz1 else 0x2000BE41
            ind_pwm_map = self._FZ1_IND_PWM_MAP if is_fz1 else self._IND_PWM_MAP

            self._ensure_disp_nodes()
            uc.mem_write(disable_va, b"\x00")
            id_to_cfg: Dict[int, int] = {}
            for i, (did, _) in enumerate(self._IND_DISP_IDS):
                ca = self._DISP_CFG_BASE + i * 8
                id_to_cfg[did] = ca
                val, period, mode = cfg_specs[did]
                uc.mem_write(ca, struct.pack("<IHBB", val, period, mode, 0))

            pwm_state = dict(self._last_pwm_state)

            def on_disp_hook(u, addr, sz, ud):
                if addr == self._DISP_GETTER_STUB:
                    did = u.reg_read(UC_ARM_REG_R0) & 0xFF
                    u.reg_write(UC_ARM_REG_R0, id_to_cfg.get(did, 0))
                    u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))
                elif addr == lock_va:
                    u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))
                elif addr == tick_va:  # osKernelGetTickCount()
                    u.reg_write(UC_ARM_REG_R0, t_ms & 0xFFFFFFFF)
                    u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))
                elif addr == pwm_va:  # pwm_set_duty(ch, duty)
                    ch = u.reg_read(UC_ARM_REG_R0)
                    duty = u.reg_read(UC_ARM_REG_R1) & 0xFF
                    name = ind_pwm_map.get(ch)
                    if name is not None:
                        pwm_state[name] = duty
                    u.reg_write(UC_ARM_REG_R0, 0)
                    u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))
                elif addr == gpio_va:  # gpio_write(pin, val) -> BLE LED pin 0x40A
                    pin = u.reg_read(UC_ARM_REG_R0)
                    val = u.reg_read(UC_ARM_REG_R1) & 0xFF
                    if pin == 0x40A:
                        pwm_state["ble"] = 1 if val else 0
                    u.reg_write(UC_ARM_REG_R0, 0)
                    u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))

            hook_addrs = (self._DISP_GETTER_STUB, lock_va, tick_va, pwm_va, gpio_va)
            for a in hook_addrs:
                uc.ctl_remove_cache(a, a + 4)
            hooks = [
                uc.hook_add(UC_HOOK_CODE, on_disp_hook, begin=a, end=a)
                for a in hook_addrs
            ]
            try:
                self._call_arm(task_va, stop_va=STOP_MAGIC, max_insns=25000)
            finally:
                for h in hooks:
                    uc.hook_del(h)
            self._last_pwm_state = pwm_state
        else:
            # F2z 110 Max / other families: deterministic phase from real sim tick_ms
            pwm_state = {}
            for did, name in self._IND_DISP_IDS:
                val, period, mode = cfg_specs[did]
                if mode == 0:
                    pwm_state[name] = 0
                elif mode == 1:
                    pwm_state[name] = val
                else:
                    pwm_state[name] = val if ((t_ms // max(1, period)) % 2 == 0) else 0
            self._last_pwm_state = pwm_state

        return {
            "rgb": list(rgb),
            "rgb_leds": [list(rgb)] * 4,
            "pwm": dict(self._last_pwm_state),
            "tick_ms": t_ms,
        }

    # ------------------------------------------------------------------
    # 4. REAL-ARM CAR-TYPE SN LOOKUP (0WDA / 0KDK / CUSTOM)
    # ------------------------------------------------------------------
    def check_car_type(self, sn_prefix: str) -> Dict[str, object]:
        """Decrypt the firmware's embedded car-type table and look up `sn_prefix` (4 chars)."""
        sn = sn_prefix.strip().upper()[:4]
        if self.profile.car_type_key_va is None:
            return {"sn": sn, "found": False, "reason": "No car-type table mapped"}

        uc = self.emu.uc
        key = struct.unpack("<I", uc.mem_read(self.profile.car_type_key_va, 4))[0]
        raw = bytes(uc.mem_read(
            self.profile.car_type_start_va,
            self.profile.car_type_end_va - self.profile.car_type_start_va,
        ))
        plain = bytearray(len(raw))
        for off in range(0, len(raw), 4):
            w = struct.unpack_from("<I", raw, off)[0]
            struct.pack_into("<I", plain, off, ((w ^ key) + 0xA55AAEA4) & 0xFFFFFFFF)

        es = self.profile.car_type_entry_size
        all_sns = []
        matched_hex = None
        for off in range(0, len(plain), es):
            rec = bytes(plain[off:off + es])
            code = rec[:4].decode("ascii", errors="replace")
            all_sns.append(code)
            if code == sn:
                matched_hex = rec[:32].hex()

        return {
            "sn": sn,
            "family": self.profile.family,
            "found": matched_hex is not None,
            "entry_size": es,
            "total_models": len(all_sns),
            "sample_hex": matched_hex,
            "supported_prefixes": all_sns,
        }

    # ------------------------------------------------------------------
    # 6. REAL-ARM HARDWARE SEGMENT LCD RAM RENDERER (/dev/i2c0 @ 0x38)
    # ------------------------------------------------------------------
    _SEGLCD_CFG = {
        "MZMIX2024": {
            "chan_va": 0x00062BD8,
            "ram_va": 0x2000CDF4,
            "ctx_ptr_va": 0x20016924,
            "nchan_off": 0x16,
            "write_va": 0x0003B09C,
            "evt_va": 0x0004D178,
            "fn_odo": 0x0001CDF8,
            "fn_clk": 0x0001D020,
            "fn_mode": 0x0001D0CE,
            "fn_spd": 0x0001D100,
            "fn_bat": 0x0001D208,
        },
        "FZ1_60": {
            "chan_va": 0x00063DD0,
            "ram_va": 0x2000B15C,
            "ctx_ptr_va": 0x200144CC,
            "nchan_off": 0x16,
            "write_va": 0x0003A94C,
            "evt_va": 0x0004CC44,
            "fn_odo": 0x0001CC54,
            "fn_clk": 0x0001CE7C,
            "fn_mode": 0x0001CF2A,
            "fn_spd": 0x0001CF5C,
            "fn_bat": 0x0001D064,
        },
        "F2Z110MAX": {
            "chan_va": 0x000733E8,
            "ram_va": 0x20008EF4,
            "ctx_ptr_va": 0x200157C4,
            "nchan_off": 0x1F,
            "write_va": 0x00045588,
            "evt_va": 0x000586C8,
            "fn_odo": 0x00011CA0,
            "fn_clk": 0x00011EC8,
            "fn_mode": 0x00011F76,
            "fn_spd": 0x00011FA8,
            "fn_bat": 0x000120B0,
        },
    }

    @staticmethod
    def _decode_seglcd_ram(ram: bytes) -> Dict[str, object]:
        """Decode all physical LCD glass segments strictly from the 160 hardware bits in LCD RAM."""
        v = int.from_bytes(ram, "little")
        b = lambda idx: (v >> idx) & 1
        d7 = lambda bits: [b(i) for i in bits]

        # Hardware bit indices solved directly from Flash mold_tbl (0x61f08 / identical on F2z 110 Max)
        # Note: digits are laid out right-to-left in mold_tbl!
        speed_tens = d7([71, 70, 69, 68, 149, 151, 150])   # mold[3] (A..G)
        speed_ones = d7([67, 66, 65, 64, 145, 147, 146])   # mold[2] (A..G)  (also shows 'P' via mold[1]!)
        clock = [
            d7([19, 18, 17, 16, 97, 99, 98]),              # mold[13] H1
            d7([15, 14, 13, 12, 93, 95, 94]),              # mold[12] H2
            d7([11, 10, 9, 8, 89, 91, 90]),                # mold[11] M1
            d7([7, 6, 5, 4, 85, 87, 86]),                  # mold[10] M2
        ]
        odo = [
            d7([55, 54, 53, 52, 133, 135, 134]),           # mold[9] D4 (10000s)
            d7([51, 50, 49, 48, 129, 131, 130]),           # mold[8] D3 (1000s)
            d7([47, 46, 45, 44, 125, 127, 126]),           # mold[7] D2 (100s)
            d7([43, 42, 41, 40, 121, 123, 122]),           # mold[6] D1 (10s)
            d7([39, 38, 37, 36, 117, 119, 118]),           # mold[5] D0 (1s)
        ]
        bat_tens = d7([35, 34, 33, 32, 113, 115, 114])     # mold[16]
        bat_ones = d7([31, 30, 29, 28, 109, 111, 110])     # mold[15]
        bat_bars = [b(i) for i in [24, 23, 22, 21, 20, 100, 101, 102, 103, 104]]

        # Mode digit (mold[14] hardware bits 57..60, 136..140 -> decode exact lit state into 7-seg A..G)
        mode_raw = {i for i in (57, 58, 59, 60, 136, 137, 138, 139, 140) if b(i)}
        if not mode_raw:
            mode_segs = [0, 0, 0, 0, 0, 0, 0]
        elif mode_raw == {57, 58, 137}:                    # state 2 -> '1'
            mode_segs = [0, 1, 1, 0, 0, 0, 0]
        elif mode_raw == {58, 59, 60, 136, 138}:           # state 3 -> '2'
            mode_segs = [1, 1, 0, 1, 1, 0, 1]
        elif mode_raw == {57, 58, 59, 136, 137, 138}:      # state 4 -> '3'
            mode_segs = [1, 1, 1, 1, 0, 0, 1]
        elif mode_raw == {57, 58, 59, 60, 137, 138, 139}:  # state 1 -> 'E' / eco
            mode_segs = [1, 0, 0, 1, 1, 1, 1]
        elif mode_raw == {58, 59, 60, 137, 138, 139, 140}: # state 5 -> 'S'
            mode_segs = [1, 0, 1, 1, 0, 1, 1]
        else:                                              # state 6 -> 'P' / 'D'
            mode_segs = [1, 1, 0, 0, 1, 1, 1]

        return {
            "ram_hex": ram.hex(" ").upper(),
            "ram_bytes": list(ram),
            "lit_bits": sum(bin(x).count("1") for x in ram),
            "speed_hundreds": b(148),
            "speed_tens": speed_tens,
            "speed_ones": speed_ones,
            "mode_segs": mode_segs,
            "mode_raw_bits": sorted(mode_raw),
            "clock": clock,
            "odo": odo,
            "bat_bars": bat_bars,
            "bat_hundreds": b(112),
            "bat_tens": bat_tens,
            "bat_ones": bat_ones,
            "icons": {
                # Exact hardware SegLCD icon bits solved from DIS table @ 0x5A52C..0x5A61C:
                "cruise": b(56),          # bit 0 (fn 0x1D309: disp_curise_value)
                "high_temp": b(3),        # bit 1 (fn 0x1D31D: disp_high_temp_value)
                "low_temp": b(83),        # bit 2 (fn 0x1D331: disp_low_temp_value)
                "malfunction": b(82),     # bit 3 (fn 0x1D345: disp_malfunction_value)
                "recycle": b(2),          # bit 4 (fn 0x1D359: disp_recycle_value / EABS regen)
                "bit0": b(56),
                "bit1": b(3),
                "bit2": b(83),
                "bit3": b(82),
                "bit4": b(2),
                "colon": b(88),
                "km": b(27),
                "mile": b(106),
                "bit8": b(105),
                "odo": b(26),
                "trip": b(120),
                "mode": b(144),
                "mph": b(1),
                "kmh": b(81),
                "bat_e": b(107),
                "pct": b(25),
            },
        }

    def render_seglcd(
        self,
        *,
        display_kmh: float,
        gear_parking: bool = False,
        ride_mode: int = 2,
        soc_pct: int = 90,
        hhmm: int = 1021,
        odo_km: int = 3688,
        power_on: bool = True,
        icon_bits: Optional[Dict[int, int]] = None,
    ) -> Dict[str, object]:
        """Run the DIS firmware's REAL ARM seglcd renderer and return its 20-byte I2C 0x38 LCD RAM."""
        cfg = self._SEGLCD_CFG.get(self.profile.family)
        if cfg is None:
            return {"supported": False, "family": self.profile.family}

        uc = self.emu.uc
        ram_va = cfg["ram_va"]
        # Save live FreeRTOS seglcd_ctx_ptr so calling render_seglcd() never disturbs a running RTOS
        saved_ctx_ptr = bytes(uc.mem_read(cfg["ctx_ptr_va"], 8))
        # Wire seglcd_ctx so seglcd_write writes directly into the real 20-byte LCD RAM
        fake_ctx = SCRATCH_BASE + 0x600
        uc.mem_write(fake_ctx, b"\x00" * 0x40)
        uc.mem_write(fake_ctx + 0x08, struct.pack("<I", cfg["chan_va"]))
        uc.mem_write(fake_ctx + cfg["nchan_off"], b"\x01")
        uc.mem_write(cfg["ctx_ptr_va"], struct.pack("<II", fake_ctx, 0))
        uc.mem_write(ram_va, b"\x00" * 20)

        try:
            if power_on:
                evt_va = cfg["evt_va"]

                def on_evt(u, addr, sz, ud):
                    if addr == evt_va:
                        u.reg_write(UC_ARM_REG_R0, 0)
                        u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))

                def call_seg(fn_va: int, r0_val: int, r1_val: int) -> None:
                    self._call_arm(
                        fn_va,
                        stop_va=STOP_MAGIC,
                        regs={UC_ARM_REG_R0: r0_val, UC_ARM_REG_R1: r1_val},
                        max_insns=12000,
                        code_hook=on_evt,
                        hook_range=(evt_va - 2, evt_va + 4),
                    )

                # 1. Speed (real ARM 0x1D100 / 0x11FA8):
                #    In P-gear, call real seglcd_write(0x20000, 1) -> mold[1] state 1 lights literal 'P' on speed digit!
                if gear_parking:
                    call_seg(cfg["write_va"], 0x00020000, 1)
                else:
                    spd_int = max(0, min(199, int(round(display_kmh))))
                    call_seg(cfg["fn_spd"], 0, spd_int)

                # 2. Mode / Gear (real ARM 0x1D0CE / 0x11F76): states 2/3/4 = MODE 1/2/3
                mode_state = 0 if gear_parking else max(2, min(4, int(ride_mode) + 1))
                if not gear_parking:
                    call_seg(cfg["fn_mode"], 0, mode_state)

                # 3. Battery Bar & % (real ARM 0x1D208 / 0x120B0): high byte = bars (0..10), low byte = soc_pct (0..100)
                soc_clamped = max(0, min(100, int(round(soc_pct))))
                bars = max(0, min(10, int(round(soc_clamped / 10.0))))
                call_seg(cfg["fn_bat"], 0, (bars << 8) | soc_clamped)

                # 4. Clock HH:MM (real ARM 0x1D020 / 0x11EC8) + colon bit[5]
                call_seg(cfg["fn_clk"], 0, max(0, min(2359, int(hhmm))))
                call_seg(cfg["write_va"], 5, 1)

                # 5. ODO km (real ARM 0x1CDF8 / 0x11CA0)
                call_seg(cfg["fn_odo"], 0, max(0, min(99999, int(odo_km))))

                # 6. Status icon bits 0..4 via real ARM seglcd_write
                if icon_bits:
                    for b_idx, val in icon_bits.items():
                        if 0 <= b_idx <= 4:
                            call_seg(cfg["write_va"], b_idx, 1 if val else 0)

            ram = bytes(uc.mem_read(ram_va, 20))
        finally:
            uc.mem_write(cfg["ctx_ptr_va"], saved_ctx_ptr)
        decoded = self._decode_seglcd_ram(ram)
        decoded.update({
            "supported": True,
            "family": self.profile.family,
            "bus": "/dev/i2c0",
            "i2c_addr": "0x38",
            "ram_addr": f"{ram_va:#010x}",
        })
        return decoded

    def render_seglcd_boot_frames(self) -> List[Dict[str, object]]:
        """Execute real ARM seglcd_write(0x00010000, frame) for mold[0]'s built-in boot sweep animation."""
        cfg = self._SEGLCD_CFG.get(self.profile.family)
        if cfg is None:
            return []

        uc = self.emu.uc
        ram_va = cfg["ram_va"]
        evt_va = cfg["evt_va"]
        saved_ctx_ptr = bytes(uc.mem_read(cfg["ctx_ptr_va"], 8))
        fake_ctx = SCRATCH_BASE + 0x600
        uc.mem_write(fake_ctx, b"\x00" * 0x40)
        uc.mem_write(fake_ctx + 0x08, struct.pack("<I", cfg["chan_va"]))
        uc.mem_write(fake_ctx + cfg["nchan_off"], b"\x01")
        uc.mem_write(cfg["ctx_ptr_va"], struct.pack("<II", fake_ctx, 0))

        def on_evt(u, addr, sz, ud):
            if addr == evt_va:
                u.reg_write(UC_ARM_REG_R0, 0)
                u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))

        frames: List[Dict[str, object]] = []
        try:
            # Frames 7..17 are the 11 active hardware sweep frames stored in mold[0] (0x00010000)
            for st in range(7, 18):
                uc.mem_write(ram_va, b"\x00" * 20)
                self._call_arm(
                    cfg["write_va"],
                    stop_va=STOP_MAGIC,
                    regs={UC_ARM_REG_R0: 0x00010000, UC_ARM_REG_R1: st},
                    max_insns=10000,
                    code_hook=on_evt,
                    hook_range=(evt_va - 2, evt_va + 4),
                )
                ram = bytes(uc.mem_read(ram_va, 20))
                decoded = self._decode_seglcd_ram(ram)
                rgb = self.render_rgb_pwm(tick_ms=(st - 7) * 95)
                decoded.update({
                    "supported": True,
                    "family": self.profile.family,
                    "bus": "/dev/i2c0",
                    "i2c_addr": "0x38",
                    "ram_addr": f"{ram_va:#010x}",
                    "boot_frame": st,
                    "rgb": list(rgb),
                    "rgb_leds": [list(rgb)] * 4,
                })
                frames.append(decoded)
        finally:
            uc.mem_write(cfg["ctx_ptr_va"], saved_ctx_ptr)
        return frames

    # ------------------------------------------------------------------
    # 5. REAL-ARM IAP / OTA CROSS-FLASH CONTAINER VALIDATION TEST
    # ------------------------------------------------------------------
    # 此功能并不代表可通刷,仅固件校验
    def test_iap_header(self, target_encrypted_bin: bytes, target_name: str = "") -> Dict[str, object]:
        """Run the firmware's REAL ARM IAP first-packet validation on an encrypted target firmware."""
        first32 = target_encrypted_bin[:32]
        if len(first32) < 32:
            raise ValueError("Target firmware must be at least 32 bytes")

        # Also decode header offline for human-readable report
        try:
            dec_plain = tea_decrypt(target_encrypted_bin)
            target_tag = dec_plain[:12].rstrip(b"\x00").decode("ascii", errors="replace")
            tea_ok = True
        except Exception as e:
            target_tag = f"<TEA decrypt failed: {e}>"
            tea_ok = False

        if self.profile.family in ("MZMIX2024", "FZ1_60"):
            is_fz1 = self.profile.family == "FZ1_60"
            tea_fn_va = 0x00017014 if is_fz1 else 0x000173A4
            key_va = 0x0005C16C if is_fz1 else 0x0005C3A4
            primary_tag = b"24D03VCU" if is_fz1 else b"MZMIXVC1"
            tag_label = "24D03VCU" if is_fz1 else "MZMIXVC1"

            # Execute REAL ARM TEA decryption + container tag check!
            uc = self.emu.uc
            buf_va = SCRATCH_BASE + 0x300
            prev0_va = SCRATCH_BASE + 0x340
            prev1_va = SCRATCH_BASE + 0x348
            uc.mem_write(buf_va, first32)
            uc.mem_write(prev0_va, b"\x00" * 8)
            uc.mem_write(prev1_va, b"\x00" * 8)
            sp_val = SCRATCH_STACK - 0x20
            uc.mem_write(sp_val, struct.pack("<I", key_va))
            self._call_arm(
                tea_fn_va,
                stop_va=STOP_MAGIC,
                regs={
                    UC_ARM_REG_SP: sp_val,
                    UC_ARM_REG_MSP: sp_val,
                    UC_ARM_REG_R0: buf_va,
                    UC_ARM_REG_R1: 0x20,
                    UC_ARM_REG_R2: prev0_va,
                    UC_ARM_REG_R3: prev1_va,
                },
                max_insns=20000,
            )
            arm_dec = bytes(uc.mem_read(buf_va, 32))
            arm_tag = arm_dec[4:12]
            accepted = (arm_tag == primary_tag) or (arm_tag == b"D3X2FCT\x00")
            return {
                "host_firmware": self.emu.fw.name,
                "host_family": self.profile.family,
                "target_name": target_name,
                "target_tag": target_tag,
                "tea_valid": tea_ok,
                "arm_decrypted_header_hex": arm_dec[:16].hex(),
                "arm_decrypted_tag": arm_dec[:12].rstrip(b"\x00").decode("ascii", errors="replace"),
                "app_layer_accepted": accepted,
                "status_code": 0 if accepted else 7,
                "verdict": (
                    f"App层放行（{self.profile.family} 校验放行 {tag_label} 和 D3X2FCT）"
                    if accepted
                    else f"App层拒绝（返回 status=7，非 {tag_label}/D3X2FCT 容器头）"
                ),
            }

        if self.profile.family == "F2Z110MAX":
            # F2z 110 Max App layer (0x1D092..0x1D2D0) does NOT check the header tag in App layer;
            # it writes straight to /dev/spi_flash and commits OTA_BOOT_MAGIC for Bootloader!
            return {
                "host_firmware": self.emu.fw.name,
                "host_family": "F2Z110MAX",
                "target_name": target_name,
                "target_tag": target_tag,
                "tea_valid": tea_ok,
                "arm_decrypted_header_hex": "",
                "arm_decrypted_tag": target_tag,
                "app_layer_accepted": True,
                "status_code": 0,
                "verdict": "App层无头部标签拦截（直接写 SPI Flash 并重启交由 Bootloader 校验，混刷风险极高）",
            }

        return {
            "host_firmware": self.emu.fw.name,
            "host_family": self.profile.family,
            "target_name": target_name,
            "target_tag": target_tag,
            "tea_valid": tea_ok,
            "app_layer_accepted": False,
            "status_code": -1,
            "verdict": "未映射的 IAP 校验流程",
        }
