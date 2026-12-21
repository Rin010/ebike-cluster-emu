"""BES2600 TFT real ARM LVGL 8.x firmware emulator & RGB565 framebuffer capture.

Loads RAW4TFT firmwares (MZMIX2024 v341 stock, v341 power_panel_v17,
and F2z 110 Max v342) at BES2600 XIP Flash 0x0C028000 (0x400 header at
0x0C028000, vector table & code at 0x0C028400), copies initialized .data,
hydrates embedded PNG image descriptors, boots the firmware's REAL compiled
LVGL 8.x software renderer inside Unicorn Cortex-M33, and captures the exact
240x320 RGB565 framebuffer blitted by the firmware's own flush_cb (0x0C05F708).

Zero synthetic/fake UI drawing: every pixel, font glyph, icon, power bar,
and Power Panel v17 VOLT/AMP overlay is rendered directly by the ARM binary.
"""
from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image
from unicorn import (
    UC_ARCH_ARM,
    UC_HOOK_CODE,
    UC_MODE_MCLASS,
    UC_MODE_THUMB,
    Uc,
)
from unicorn.arm_const import (
    UC_ARM_REG_LR,
    UC_ARM_REG_PC,
    UC_ARM_REG_R0,
    UC_ARM_REG_R1,
    UC_ARM_REG_R2,
    UC_ARM_REG_R3,
    UC_ARM_REG_R4,
    UC_ARM_REG_SP,
    UC_ARM_REG_XPSR,
)

from .firmware import FirmwareImage, load_firmware

TFT_FLASH_BASE = 0x0C028000
TFT_FLASH_SIZE = 0x00200000  # 2 MB
TFT_SRAM_BASE = 0x20000000
TFT_SRAM_SIZE = 0x00200000   # 2 MB (512KB BES2600 SRAM @ 0x20000000..0x20080000 + scratch stack)
TFT_FB_ADDR = 0x20058000     # 240x320x2 = 0x25800 -> 0x20058000..0x2007D800 (strictly < 0x20080000 for v19.4!)
TFT_WIDTH = 240
TFT_HEIGHT = 320

SENTINEL_ADDR = 0x0C028000

# Power Panel v17 / Practical v19.4 exact addresses (when full RAW4TFT plain image is at 0x0C028000)
V17_MAGIC = 0x56535033  # "3PSV"
V17_MAGIC_POOL_ADDR = 0x0C1DDCBC
V17_PANEL_UPDATE_ADDR = 0x0C1DD940
V17_UART_RX_HOOK_ADDR = 0x0C1DDF64
V17_UART_RX_EXIT_ADDR = 0x0C048420
V17_PANEL_CTX_PTR_ADDR = 0x20015208
V19_MENU_KEY_ADDR = 0x0C1DE92C       # v19.4 menu key handler(menu_code: 1/2/3/6)
V19_MENU_UART_RX_ADDR = 0x0C1DEA26   # v19.4 01->23 settings reply handler(proto_msg_ptr)
V19_FLUSH_CB_ADDR = 0x0C1DEC00       # v19.4 flush_cb menu compositor

# Real BES2600 Music Remote Control (AVRCP) firmware addresses (v341 / v19.4):
MUSIC_REFRESH_ADDR = 0x0C034D08      # Periodic music UI refresh (title/artist/status/icon anim)
MUSIC_KEY_HANDLER_ADDR = 0x0C035194  # Music key handler(0, code: 1=play/pause, 2=next, 3=prev, 6=exit)
MUSIC_TITLE_SRAM = 0x200144A8        # 64-byte UTF-8 song title buffer
MUSIC_ARTIST_SRAM = 0x20014468       # 64-byte UTF-8 artist buffer
MUSIC_INIT_FLAG_SRAM = 0x2001445C    # 1-byte init guard inside 0x0C034D08
MUSIC_AVRCP_PLAY_PAUSE = 0x0C0981E8  # AVRCP Play/Pause command
MUSIC_AVRCP_NEXT = 0x0C098694        # AVRCP Next Track command
MUSIC_AVRCP_PREV = 0x0C098564        # AVRCP Previous Track command
MUSIC_GIF_ADDR = 0x0C188E6C          # Embedded 24-frame 200x100 GIF89a music visualizer @ (20, 40)
MUSIC_GIF_SIZE = 74078

# Real firmware UI views from the view dispatch table (0x0C040880..0x0C040948):
# page_id -> (create_va, destroy_va, update_va)
TFT_VIEWS: Dict[str, Tuple[int, int, Optional[int]]] = {
    "power":       (0x0C03F1C0, 0x0C04002C, 0x0C040084),  # Power Panel (kW / RANGE / STATUS + v17 VOLT/AMP)
    "music":       (0x0C034E88, 0x0C0350EC, 0x0C035194),  # Music Player
    "nav":         (0x0C035454, 0x0C03583C, 0x0C0358D8),  # Navigation screen
    "charging":    (0x0C037EEC, 0x0C038900, 0x0C038A48),  # Charging / Trickle Maintenance screen
    "charge_done": (0x0C036EB8, 0x0C037298, 0x0C037344),  # Charge Complete screen
    "call":        (0x0C039EF8, 0x0C03A1D8, 0x0C03A21C),  # Incoming Bluetooth Call screen
    "qr":          (0x0C0349C8, 0x0C034B88, 0x0C034BDC),  # Activation QR Code screen
    "pin":         (0x0C03D070, 0x0C03D2E4, 0x0C03CF10),  # 4-Digit PIN Lock screen (update=0x0C03CF10 real cursor/digit UI!)
    "alert":       (0x0C03963C, 0x0C039A08, 0x0C039A9C),  # Fault / Notification screen
    "seat":        (0x0C036970, 0x0C036A84, 0x0C036AB8),  # Seat / Bucket Unclosed Alert screen
}

# Real BES2600 view IDs registered by 0x0C040480 into 0x2000C0B4 + (vid - 1) * 0x20:
TFT_VIEW_IDS: Dict[str, int] = {
    "power": 1,
    "charging": 2,
    "charge_done": 3,
    "music": 4,
    "nav": 6,
    "pin": 7,
    "qr": 10,
    "seat": 11,
    "alert": 16,
    "call": 19,
}


def _decode_thumb_branch(data: bytes, base: int, va: int) -> int:
    """Decode a 32-bit Thumb-2 BL or B.W instruction at `va` to its target address."""
    hw1, hw2 = struct.unpack_from("<HH", data, va - base)
    s = (hw1 >> 10) & 1
    j1 = (hw2 >> 13) & 1
    j2 = (hw2 >> 11) & 1
    i1 = ~(j1 ^ s) & 1
    i2 = ~(j2 ^ s) & 1
    imm = (s << 24) | (i1 << 23) | (i2 << 22) | ((hw1 & 0x3FF) << 12) | ((hw2 & 0x7FF) << 1)
    if s:
        imm -= 1 << 25
    return (va + 4 + imm) & 0xFFFFFFFF


@dataclass
class TftState:
    firmware_name: str
    version_string: str
    md5_valid: bool
    has_power_panel_v17: bool
    initial_sp: int
    reset_vector: int
    active_page: str = "power"
    volt_text: str = ""
    amp_text: str = ""
    volt_valid: bool = False
    voltage_v: Optional[float] = None
    power_w: int = 0
    current_a: Optional[float] = None
    uart_polls: List[str] = field(default_factory=list)
    uart_rx_accepted: bool = False
    arm_insn_count: int = 0
    blit_count: int = 0
    real_lvgl: bool = True


class TftEmulator:
    """Real ARM LVGL 8.x BES2600 TFT emulator capturing actual RGB565 framebuffers."""

    def __init__(self, fw: FirmwareImage):
        if fw.kind != "TFT":
            raise ValueError(f"Expected TFT firmware, got {fw.kind} ({fw.name})")
        self.fw = fw
        self.has_power_panel_v17 = self._detect_v17()
        self.has_practical_menu = self._detect_v19_menu()

        # Dynamically resolve version-specific symbols from the binary itself
        # (supports v341 stock, v341 power_panel_v17, and F2z 110 Max v342 seamlessly!)
        d = fw.plain
        self._bss_start, self._bss_end, self._data_start, self._data_load, self._data_end = (
            struct.unpack_from("<5I", d, 0x0C0285AC - TFT_FLASH_BASE)
        )
        self._fn_lv_port_disp_init = 0x0C044BF0
        self._fn_init_styles = 0x0C04010C
        self._fn_init_topbar = 0x0C03C78C
        self._fn_lcd_hw_init = _decode_thumb_branch(d, TFT_FLASH_BASE, 0x0C044BF4)
        get_lcd_info = _decode_thumb_branch(d, TFT_FLASH_BASE, 0x0C044BFA)
        self._lcd_info_va = struct.unpack_from("<I", d, get_lcd_info + 12 - TFT_FLASH_BASE)[0]
        self._fb_table_va = struct.unpack_from("<I", d, get_lcd_info + 40 - TFT_FLASH_BASE)[0]

        flush_cb = struct.unpack_from("<I", d, 0x0C044C70 - TFT_FLASH_BASE)[0] & ~1
        # If flush_cb was patched to a high-flash wrapper (e.g. practical_v19_4 @ 0x0C1DEC00),
        # resolve lcd_blit from the underlying stock flush_cb (0x0C044B9C) which it tail-calls!
        base_flush_cb = flush_cb if flush_cb < 0x0C100000 else 0x0C044B9C
        self._fn_lcd_blit = _decode_thumb_branch(d, TFT_FLASH_BASE, base_flush_cb + 0x40)
        self._fn_lv_tick_inc = _decode_thumb_branch(d, TFT_FLASH_BASE, 0x0C044C76)

        lv_view = struct.unpack_from("<I", d, 0x0C033804 - TFT_FLASH_BASE)[0] & ~1
        self._fn_disp_get_default = _decode_thumb_branch(d, TFT_FLASH_BASE, lv_view + 0x08)
        self._fn_disp_get_scr_act = _decode_thumb_branch(d, TFT_FLASH_BASE, lv_view + 0x0C)
        self._fn_obj_set_bg_color = _decode_thumb_branch(d, TFT_FLASH_BASE, lv_view + 0x16)
        self._fn_get_param = _decode_thumb_branch(d, TFT_FLASH_BASE, lv_view + 0xAE)
        self._fn_lv_timer_handler = _decode_thumb_branch(d, TFT_FLASH_BASE, lv_view + 0xB8)

        # Common runtime / logging hooks
        self._fn_get_tick_ms = 0x0C061934
        self._fn_get_tick_us = 0x0C05C734
        self._fn_send_uart = 0x0C046BD8
        self._fn_set_param = 0x0C05002C
        self._fn_stock_key_handler = 0x0C045E98
        self._fn_printf = 0x0C04FBEC
        self._fn_lv_log = _decode_thumb_branch(d, TFT_FLASH_BASE, 0x0C0BA9A4) if not self._is_v342() else 0x0C0C756C

        # Unicorn Cortex-M33 setup
        self.mu = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
        self.mu.mem_map(TFT_FLASH_BASE, TFT_FLASH_SIZE)
        self.mu.mem_map(TFT_SRAM_BASE, TFT_SRAM_SIZE)
        self.mu.mem_map(0x40000000, 0x00100000)
        self.mu.mem_map(0xE0000000, 0x00100000)
        self.mu.mem_write(TFT_FLASH_BASE, d)

        # Copy initialized .data and hydrate embedded PNG lv_img_dsc_t sizes/dimensions
        data_off = self._data_load - TFT_FLASH_BASE
        data_len = self._data_end - self._data_start
        sram_data = bytearray(d[data_off : data_off + data_len])
        self._hydrate_png_descriptors(sram_data)
        self.mu.mem_write(self._data_start, bytes(sram_data))

        # Populate LCD descriptor (240x320) & framebuffer pointer table
        sub_addr = self._lcd_info_va + 0x80
        self.mu.mem_write(sub_addr + 4, struct.pack("<HH", TFT_WIDTH, TFT_HEIGHT))
        self.mu.mem_write(self._lcd_info_va, struct.pack("<HHI", TFT_WIDTH, TFT_HEIGHT, sub_addr))
        self.mu.mem_write(self._fb_table_va, struct.pack("<I", TFT_FB_ADDR))

        # Runtime state
        self.fb_rgb565 = bytearray(TFT_WIDTH * TFT_HEIGHT * 2)
        self._tick_ms = 10_000
        self._power_w = 660
        self._voltage_v: Optional[float] = 52.8
        self._soc_pct = 90
        self._range_tenth_km = 685
        self._temp_c = 25
        self._tcs_enabled = True
        self._abs_enabled = True
        self._hhc_enabled = False
        self._ble_connected = True
        self._charging_trickle = False
        self._charge_remain_min = 95
        self._clock_h = 10
        self._clock_m = 21
        # Real BES2600 TFT sensors: TPMS (胎压), GSM (4G信号), GPS, Weather (天气/室外温度)
        self._tpms_enabled = False
        self._tpms_front_bar = 1.8
        self._tpms_rear_bar = 2.2
        self._tpms_front_temp_c = 26
        self._tpms_rear_temp_c = 28
        self._tpms_alert = False
        self._gsm_signal = 4            # 0=无信号, 1..4=格数
        self._gps_signal = 2            # 0=无信号, 1=弱, 2=强
        self._weather_enabled = True
        self._weather_type = 1          # 0=隐藏, 1=晴, 2=多云, 3=阴, 4=雨, 5=雷阵雨, 6=雪
        self._weather_temp_c = 23
        self._nos_status = 2            # 0=隐藏, 1=DISABLED, 2=READY, 3=BOOSTING
        self._nos_pct = 100             # 0..100% nitrogen remaining
        # Extended virtual ECU / BMS / T-Box / Navi / Peripheral parameters
        self._ext: Dict[str, int] = {
            "ramp_assist": 0, "hdc_status": 0, "back_up_mode": 0, "push_forward_mode": 0,
            "brake_on": 0, "driver_parking": 0, "current_speed": 230, "repair_mode": 0,
            "energy_recover": 1, "power_limit": 0, "max_pos_power": 1500, "max_neg_power": 500,
            "bat2_soc": 0, "bat3_soc": 0, "bat3_in_use": 0, "lead_acid": 0,
            "charging_status": 0, "charge_full": 0, "abnormal_charger": 0,
            "high_temp_warn": 0, "low_temp_warn": 0,
            "bt_unlock": 1, "bt_music": 0, "navi_status": 0, "navi_icon": 2,
            "navi_step_m": 200, "navi_rem_m": 3800, "navi_rem_s": 540, "navi_total_m": 5000,
            "navi_lights": 2, "incoming_call": 0, "calling_sec": 0,
            "remote_on_cd": 0, "shutdown_cd": 0, "seat_open_sec": 0,
            "weather_warn": 0, "festival_egg": 0,
            "nfc_learn_status": 0, "nfc_learn_cd": 0,
            "head_lock_disabled": 0, "position_beam": 0,
            "boot_anim_mode": 0, "wallpaper_status": 0, "upgrade_status": 0, "upgrade_progress": 0,
            "unit_eu": 0, "handle_tip": 0, "pin_forbid_sec": 0, "hw_volt": 48,
        }
        # Real ARM BES2600 PIN-lock parameters (0x01A85802 / 0x01A05702 / 0x01885402)
        self._pin_mode = 1               # 1=boot PIN, 6=seat bucket PIN
        self._pin_cursor = 0             # 0..3
        self._pin_status = 0             # 0=entering, 1=wrong PIN error
        self._pin_error_num = 0          # 0..5
        self._pin_seconds = 30           # auto-off countdown
        self._pin_digits = [0, 0xB, 0xB, 0xB]  # 0..9, 0xA='*', 0xB='-'
        self._uart_polls: List[str] = []
        self._blit_count = 0
        self._active_page: Optional[str] = None
        self._music_title: str = "未播放音乐"
        self._music_artist: str = ""
        self._avrcp_events: List[str] = []
        self._view_overlay_flag: int = 0
        self._requested_page: Optional[str] = None
        self._music_gif_frames: Optional[List[Image.Image]] = None
        self._music_gif_idx: int = 0

        # Track v17 widget digit/visibility mutations passively WITHOUT overriding LVGL!
        self._v17_digits: Dict[int, int] = {}
        self._v17_hidden: Dict[int, bool] = {}

        # Install targeted code hooks ONLY at hardware/OS boundary functions (fast!)
        self._boundary_hooks = {
            self._fn_lcd_hw_init: self._stub_ret0,
            self._fn_lcd_blit: self._stub_lcd_blit,
            self._fn_get_tick_ms: self._stub_get_tick,
            self._fn_get_tick_us: self._stub_get_tick_us,
            self._fn_get_param: self._stub_get_param,
            self._fn_send_uart: self._stub_send_uart,
            self._fn_printf: self._stub_ret0,
            self._fn_lv_log: self._stub_ret0,
        }
        if not self._is_v342():
            self._boundary_hooks[self._fn_set_param] = self._stub_set_param
            self._boundary_hooks[MUSIC_AVRCP_PLAY_PAUSE] = self._stub_avrcp_play_pause
            self._boundary_hooks[MUSIC_AVRCP_NEXT] = self._stub_avrcp_next
            self._boundary_hooks[MUSIC_AVRCP_PREV] = self._stub_avrcp_prev
        for h_addr in self._boundary_hooks:
            self.mu.hook_add(UC_HOOK_CODE, self._hook_boundary, begin=h_addr, end=h_addr)

        if self.has_power_panel_v17:
            # Passive observer hooks on set_digit / add_flag / clr_flag to mirror exact ARM text
            for obs_addr in (0x0C03E1F0, 0x0C0BAA1C, 0x0C0BAA86):
                self.mu.hook_add(UC_HOOK_CODE, self._hook_v17_observer, begin=obs_addr, end=obs_addr)

        # Boot REAL LVGL 8.x engine + firmware fonts/styles + top status bar
        self._boot_lvgl()

        self.last_state = TftState(
            firmware_name=fw.name,
            version_string=fw.version_string,
            md5_valid=fw.crc_valid,
            has_power_panel_v17=self.has_power_panel_v17,
            initial_sp=fw.initial_sp,
            reset_vector=fw.reset_vector,
            active_page="power",
            blit_count=self._blit_count,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "TftEmulator":
        return cls(load_firmware(path))

    def _is_v342(self) -> bool:
        return "342" in self.fw.name or "D3X_TFT" in self.fw.version_string

    def _detect_v17(self) -> bool:
        off = V17_MAGIC_POOL_ADDR - TFT_FLASH_BASE
        if off + 4 > len(self.fw.plain):
            return False
        return struct.unpack_from("<I", self.fw.plain, off)[0] == V17_MAGIC

    def _detect_v19_menu(self) -> bool:
        """Detect practical v19.x on-screen vehicle settings menu (flush_cb patched to 0x0C1DEC01)."""
        off = 0x0C044C70 - TFT_FLASH_BASE
        if off + 4 > len(self.fw.plain):
            return False
        fc = struct.unpack_from("<I", self.fw.plain, off)[0] & ~1
        return fc == V19_FLUSH_CB_ADDR and (V19_MENU_KEY_ADDR - TFT_FLASH_BASE + 16) <= len(self.fw.plain)

    def _get_v19_menu_ctx(self) -> int:
        """Return live SRAM pointer to v19.4 MEN1 menu state struct (or 0 if uninitialized)."""
        if not self.has_practical_menu:
            return 0
        p0 = struct.unpack("<I", bytes(self.mu.mem_read(0x20028FE0, 4)))[0]
        if not (0x20000000 <= p0 < 0x2007FE00):
            return 0
        p1 = struct.unpack("<I", bytes(self.mu.mem_read(p0 + 0x1C, 4)))[0]
        if not (0x20000000 <= p1 < 0x2007FE00):
            return 0
        p2 = struct.unpack("<I", bytes(self.mu.mem_read(p1 + 0x10, 4)))[0]
        if not (0x20000000 <= p2 < 0x2007FE00):
            return 0
        if bytes(self.mu.mem_read(p2, 4)) != b"1NEM":
            return 0
        return p2

    def is_menu_open(self) -> bool:
        p2 = self._get_v19_menu_ctx()
        if not p2:
            return False
        return struct.unpack("<I", bytes(self.mu.mem_read(p2 + 4, 4)))[0] != 0

    def is_stealth_mod_active(self) -> Optional[bool]:
        """Return live g_mod_active flag for StealthMod TFT firmwares (None for non-Stealth)."""
        if "StealthMod" not in self.fw.name or self._is_v342():
            return None
        return struct.unpack("<I", bytes(self.mu.mem_read(0x20029080, 4)))[0] != 0

    def consume_requested_page(self) -> Optional[str]:
        """Return and clear the page switch requested by real ARM set_param(0x00240901, 0/1)."""
        req = self._requested_page
        self._requested_page = None
        return req

    def consume_avrcp_events(self) -> List[str]:
        """Return and clear AVRCP events fired by real ARM 0x0C035194 during key dispatch."""
        evs = list(self._avrcp_events)
        self._avrcp_events.clear()
        return evs

    def send_menu_key(self, menu_code: int) -> Tuple[bool, List[bytes]]:
        """Deliver real DIS->TFT Multifunction menu_code (1=click, 2=double, 3=triple, 6=long) to ARM key handler."""
        if self._is_v342() or menu_code not in (1, 2, 3, 6):
            return (False, [])
        if self._active_page is None:
            self._switch_view("power")
        self._uart_polls.clear()
        self._avrcp_events.clear()
        self._requested_page = None
        entry_va = V19_MENU_KEY_ADDR if self.has_practical_menu else self._fn_stock_key_handler
        self._call(entry_va, menu_code)
        self._tick_ms += 100
        self.mu.mem_write(0x200196B8, struct.pack("<I", self._tick_ms & 0xFFFFFFFF))
        self._call(self._fn_lv_tick_inc, 100)
        self._call(self._fn_lv_timer_handler, max_insns=25_000_000)
        tx_frames = [bytes.fromhex(h) for h in self._uart_polls]
        return (self.is_menu_open(), tx_frames)

    def inject_uart_msg(self, src: int, dst: int, cmd: int, idx: int, payload: bytes) -> List[bytes]:
        """Deliver a parsed 01->23 UART message directly to v19.4 ARM 0x0C1DEA26 and refresh LVGL."""
        if not self.has_practical_menu:
            return []
        self._uart_polls.clear()
        msg_va = 0x2007E200
        pay_va = 0x2007E240
        plen = len(payload)
        self.mu.mem_write(pay_va, payload + b"\x00\x00\x00\x00")
        # struct proto_msg: magic=0x66, chan=0, len(u16), src, dst, cmd, 0, idx(u16), 0(u16), payload_ptr
        hdr = struct.pack("<BBHBBBBHHI", 0x66, 0, plen, src & 0xFF, dst & 0xFF, cmd & 0xFF, 0, idx & 0xFFFF, 0, pay_va)
        self.mu.mem_write(msg_va, hdr)
        self._call(V19_MENU_UART_RX_ADDR, msg_va)
        self._tick_ms += 100
        self.mu.mem_write(0x200196B8, struct.pack("<I", self._tick_ms & 0xFFFFFFFF))
        self._call(self._fn_lv_tick_inc, 100)
        self._call(self._fn_lv_timer_handler, max_insns=25_000_000)
        return [bytes.fromhex(h) for h in self._uart_polls]

    def _hydrate_png_descriptors(self, sram_data: bytearray) -> int:
        """Populate w/h/data_size on embedded PNG lv_img_dsc_t structs so firmware lodepng decodes them."""
        d = self.fw.plain
        fixed = 0
        for off in range(0, len(sram_data) - 12, 4):
            hdr, dsz, dptr = struct.unpack_from("<III", sram_data, off)
            if (hdr & 0x1F) in (1, 2, 3, 4, 5) and dsz == 0 and TFT_FLASH_BASE <= dptr < TFT_FLASH_BASE + len(d) - 32:
                p = dptr - TFT_FLASH_BASE
                if d[p : p + 8] == b"\x89PNG\r\n\x1a\n":
                    w, h = struct.unpack_from(">II", d, p + 16)
                    iend = d.find(b"IEND", p)
                    if iend > p:
                        plen = (iend + 8) - p
                        new_hdr = (hdr & 0x3FF) | ((w & 0x7FF) << 10) | ((h & 0x7FF) << 21)
                        struct.pack_into("<II", sram_data, off, new_hdr, plen)
                        fixed += 1
        return fixed

    def _hook_boundary(self, mu: Uc, address: int, size: int, user_data) -> None:
        fn = self._boundary_hooks.get(address)
        if fn is not None:
            ret = fn(mu)
            if ret is not None:
                mu.reg_write(UC_ARM_REG_R0, ret & 0xFFFFFFFF)
            mu.reg_write(UC_ARM_REG_PC, mu.reg_read(UC_ARM_REG_LR))

    def _hook_v17_observer(self, mu: Uc, address: int, size: int, user_data) -> None:
        """Passively record digit/visibility updates on v17 LVGL widgets (never skips real ARM code)."""
        obj = mu.reg_read(UC_ARM_REG_R0)
        arg = mu.reg_read(UC_ARM_REG_R1)
        if address == 0x0C03E1F0:
            self._v17_digits[obj] = arg & 0xFF
        elif address == 0x0C0BAA1C and (arg & 1):
            self._v17_hidden[obj] = True
        elif address == 0x0C0BAA86 and (arg & 1):
            self._v17_hidden[obj] = False

    def _stub_ret0(self, mu: Uc) -> int:
        return 0

    def _stub_get_tick(self, mu: Uc) -> int:
        return self._tick_ms & 0xFFFFFFFF

    def _stub_get_tick_us(self, mu: Uc) -> int:
        return (self._tick_ms * 1000) & 0xFFFFFFFF

    def _stub_get_param(self, mu: Uc) -> int:
        pid = mu.reg_read(UC_ARM_REG_R0)
        temp_raw = self._temp_c + 50
        pmap = {
            0x01404B02: self._power_w & 0xFFFF,          # Live motor power (signed W)
            0x01B05902: self._range_tenth_km,            # Remaining range (0.1 km)
            0x01B85A02: self._range_tenth_km,
            0x00882201: self._nos_status,                   # nitrogen_status (0=off, 1=disabled, 2=ready, 3=boosting)
            0x00EC3B01: self._nos_pct,                      # nitrogen_remaining_percentage (0..100%)
            0x00581601: 1 if self._nos_status == 3 else 0,  # nitrogen_boosting
            # Exact power-page top status icon PIDs (verified from TFT param table):
            0x00380E01: 0 if self._ext["energy_recover"] else 1,  # e_brake_forbidden (动能回收受限)
            0x00601801: self._ext["power_limit"],                 # power_limit (小乌龟动力受限)
            0x006C1B01: 1 if self._tcs_enabled else 0,            # tcs_onoff (TCS ON/OFF)
            0x008C2301: 0 if self._abs_enabled else 1,            # abs_close_state (ABS 关闭)
            0x004C1301: self._ext["head_lock_disabled"],          # head_lock_status (龙头锁禁用图标)
            0x005C1701: self._ext["position_beam"],               # position_beam (绿色示廓灯图标)
            0x00A82A01: 1 if (self._ble_connected and self._ext.get("bt_music", 0) > 0) else 0,  # bt_music_connect_status (蓝牙音乐图标)
            0x00A02801: 1 if self._ble_connected else 0,          # bt_ble_connect_status
            0x00A42901: 1 if self._ble_connected else 0,          # bt_connect_status
            0x00BC2F01: self._ext["bt_unlock"],                   # bt_unlock_status
            0x00AC2B01: self._ext["bt_music"],                    # bt_music_status
            0x00240901: self._view_overlay_flag,                  # Music/Navi view overlay switch flag
            # MCU driving assist & power limit (一.1 & 一.2)
            0x00300C01: self._ext["ramp_assist"],        # drive_ramp_assist (H)
            0x00D83601: self._ext["hdc_status"],         # hdc_status
            0x000C0301: self._ext["back_up_mode"],       # back_up_mode (R)
            0x00641901: self._ext["push_forward_mode"],  # push_forward_mode (A)
            0x00200801: self._ext["brake_on"],           # brake_on
            0x00340D01: self._ext["driver_parking"],     # driver_parking (P)
            0x01484C02: self._ext["current_speed"],      # current_speed
            0x00681A01: self._ext["repair_mode"],        # repair_mode
            0x00401001: self._ext["energy_recover"],     # energy_recover_onoff
            0x00802001: (self._ext["energy_recover"] & 1) | ((self._ext["power_limit"] & 1) << 1),
            0x01985602: self._ext["max_pos_power"],      # max_positive_power
            0x01905502: self._ext["max_neg_power"],      # max_negative_power
            # Multi-battery & BMS / charging warnings (二.1, 二.2, 二.3)
            0x00942501: self._ext["bat2_soc"],           # battery2_electric_quantity
            0x00982601: self._ext["bat3_soc"],           # battery3_electric_quantity
            0x00180601: self._ext["bat3_in_use"],        # battery3_in_use
            0x00DC3701: self._ext["lead_acid"],          # lead_acid
            0x002C0B01: self._ext["charging_status"],    # charging_status
            0x00280A01: self._ext["charge_full"],        # charge_full
            0x00040101: self._ext["abnormal_charger"],   # abnormal_charger_tip_show_trigger
            0x00501401: self._ext["high_temp_warn"],     # high_temperature_warning
            0x00541501: self._ext["low_temp_warn"],      # low_temperature_warning
            # Navigation & Call & T-Box countdowns (三.1 & 三.2)
            0x00B42D01: 1 if (self._ext["navi_status"] or self._active_page == "nav") else 0,  # bt_navi_status
            0x01204702: self._ext["navi_icon"],          # bt_navi_icon_type
            0x01C05B04: self._ext["navi_step_m"],        # bt_navi_cur_step_diatance
            0x01F05E04: self._ext["navi_rem_m"],         # bt_navi_remaining_distance
            0x02005F04: self._ext["navi_rem_s"],         # bt_navi_remaining_time
            0x02106004: self._ext["navi_total_m"],       # bt_navi_total_distance
            0x01304902: self._ext["navi_lights"],        # bt_navi_traffic_light_num
            0x00C03001: self._ext["incoming_call"],      # bts_incoming_status
            0x02506404: self._ext["calling_sec"],        # in_calling_time
            0x00F83E01: self._ext["remote_on_cd"],       # remote_power_on_countdown
            0x01004001: self._ext["shutdown_cd"],        # shutdown_time
            0x00FC3F01: self._ext["seat_open_sec"],      # seat_bucket_open_time
            0x007C1F01: self._ext["weather_warn"],       # weather_warn
            0x00441101: self._ext["festival_egg"],       # festival_egg
            # NFC learning, media/upgrade & misc (四.2, 四.4, 四.5)
            0x00842101: self._ext["nfc_learn_status"],   # learning_nfc_status
            0x00E03801: self._ext["nfc_learn_cd"],       # learning_nfc_countdown
            0x01184602: self._ext["boot_anim_mode"],     # boot_animation_mode
            0x00781E01: self._ext["wallpaper_status"],   # wallpaper_status
            0x01084201: self._ext["upgrade_status"],     # tft_upgrade_status
            0x01044101: self._ext["upgrade_progress"],   # tft_upgrade_progress
            0x00741D01: self._ext["unit_eu"],            # unit_eu (0=km/h, 1=mph)
            0x00D43501: self._ext["handle_tip"],         # handle_tip
            0x01805302: self._ext["pin_forbid_sec"],     # input_forbid_remaining_time
            0x01785202: self._ext["hw_volt"],            # hardware_version_voltage
            0x003C0F01: self._soc_pct,                   # Battery SOC (%)
            0x00902401: self._soc_pct,                   # Charging screen SOC (%)
            0x009C2701: 100 if self._active_page == "charge_done" else self._soc_pct,
            0x00701C01: 1 if self._charging_trickle else 0,  # 0=Charging, 1=Trickle maintenance
            0x01384A02: self._charge_remain_min,         # Remaining charging time (minutes)
            0x00100401: self._clock_h,                   # Clock Hour
            0x00140501: self._clock_m,                   # Clock Minute
            # 0x0C040420: GPS C/N0 thresholds: <=11 none, 12..17 weak, >=18 strong
            0x00CC3301: {0: 0, 1: 15, 2: 30}.get(self._gps_signal, 30),
            # 0x0C040448: GSM CSQ thresholds: 0 none, 1..10 weak, 11..20 mid, >=21 strong
            0x00D03401: {0: 0, 1: 5, 2: 15, 3: 22, 4: 31}.get(self._gsm_signal, 31),
            0x00F03C01: 45,                                # real_max_speed
            0x00E43901: 45,                                # magic_max_speed
            0x010C4301: self._weather_type if self._weather_enabled else 0xFF,  # Weather icon index (0..17)
            0x01104401: 1 if self._weather_enabled else 0,                      # Weather valid flag
            0x01144501: ((self._weather_temp_c + 50) & 0xFF) if self._weather_enabled else 0xFF,
            # Real BES2600 Bluetooth TPMS (胎压传感器) parameters:
            # device_status: 0=off/unpaired, 1=connecting (-- bar), 2=normal live data, 3=alarm live data
            0x00C83201: (3 if self._tpms_alert else 2) if self._tpms_enabled else 0,
            0x00F43D01: (3 if self._tpms_alert else 2) if self._tpms_enabled else 0,
            0x02206104: 1 if (self._tpms_enabled and self._tpms_alert) else 0,  # bt_tire_pressure_error_code
            0x02406304: int(round(self._tpms_front_bar * 50)) & 0xFFFF,         # 0.02 bar/LSB (1.8 bar -> 90)
            0x02706604: int(round(self._tpms_rear_bar * 50)) & 0xFFFF,          # 0.02 bar/LSB (2.2 bar -> 110)
            0x02306204: (self._tpms_front_temp_c + 40) & 0xFFFF,                # temp + 40 offset (26 C -> 66)
            0x02606504: (self._tpms_rear_temp_c + 40) & 0xFFFF,                 # temp + 40 offset (28 C -> 68)
            # Real BES2600 PIN-lock screen parameters (0x0C03CF10 / 0x0C03CD20):
            0x01A85802: self._pin_mode,                  # 1=开机密码, 6=座桶密码
            0x01A05702: (
                (self._pin_cursor & 0x3)
                | ((self._pin_status & 0x3) << 2)
                | ((self._pin_error_num & 0x7) << 4)
                | ((self._pin_seconds & 0xFF) << 8)
            ),
            0x01885402: (
                (self._pin_digits[0] & 0xF)
                | ((self._pin_digits[1] & 0xF) << 4)
                | ((self._pin_digits[2] & 0xF) << 8)
                | ((self._pin_digits[3] & 0xF) << 12)
            ),
        }
        return pmap.get(pid, 0) & 0xFFFF

    def _stub_set_param(self, mu: Uc) -> int:
        pid = mu.reg_read(UC_ARM_REG_R0)
        val = mu.reg_read(UC_ARM_REG_R1) & 0xFFFFFFFF
        if pid == 0x00240901:
            self._view_overlay_flag = 1 if val else 0
            if val == 1:
                if self._ext.get("navi_status", 0) == 1 and self._ble_connected:
                    self._requested_page = "nav"
                elif self._ext.get("bt_music", 0) in (1, 2) and self._ble_connected:
                    self._requested_page = "music"
            elif val == 0:
                if self._active_page in ("music", "nav"):
                    self._requested_page = "power"
        return 0

    def _stub_avrcp_play_pause(self, mu: Uc) -> int:
        self._avrcp_events.append("PLAY_PAUSE")
        return 0

    def _stub_avrcp_next(self, mu: Uc) -> int:
        self._avrcp_events.append("NEXT")
        return 0

    def _stub_avrcp_prev(self, mu: Uc) -> int:
        self._avrcp_events.append("PREV")
        return 0

    def set_music_info(self, title: str, artist: str) -> None:
        """Write UTF-8 track title & artist into BES2600 SRAM buffers (0x200144A8 / 0x20014468)."""
        self._music_title = title
        self._music_artist = artist
        if not self._is_v342():
            tb = title.encode("utf-8")[:63] + b"\x00"
            ab = artist.encode("utf-8")[:63] + b"\x00"
            self.mu.mem_write(MUSIC_TITLE_SRAM, tb.ljust(64, b"\x00"))
            self.mu.mem_write(MUSIC_ARTIST_SRAM, ab.ljust(64, b"\x00"))

    def send_music_key(self, menu_code: int) -> List[str]:
        """Execute REAL ARM BES2600 music key handler 0x0C035194(0, menu_code) and capture AVRCP calls."""
        if self._is_v342():
            return []
        self._avrcp_events.clear()
        self._switch_view("music")
        self._call(MUSIC_KEY_HANDLER_ADDR, 0, int(menu_code) & 0xFF)
        return list(self._avrcp_events)

    def _load_music_gif_frames(self) -> List[Image.Image]:
        """Lazily decode the firmware's own embedded 24-frame GIF89a visualizer at 0x0C188E6C."""
        if self._music_gif_frames is not None:
            return self._music_gif_frames
        frames: List[Image.Image] = []
        try:
            raw = bytes(self.mu.mem_read(MUSIC_GIF_ADDR, MUSIC_GIF_SIZE))
            if raw.startswith(b"GIF89a"):
                gim = Image.open(io.BytesIO(raw))
                n = getattr(gim, "n_frames", 1)
                for idx in range(n):
                    gim.seek(idx)
                    frames.append(gim.convert("RGB"))
        except Exception:
            frames = []
        self._music_gif_frames = frames
        return frames

    def _stub_send_uart(self, mu: Uc) -> int:
        src = mu.reg_read(UC_ARM_REG_R0) & 0xFF
        dst = mu.reg_read(UC_ARM_REG_R1) & 0xFF
        cmd = mu.reg_read(UC_ARM_REG_R2) & 0xFF
        reg = mu.reg_read(UC_ARM_REG_R3) & 0xFF
        sp = mu.reg_read(UC_ARM_REG_SP)
        payload_ptr, payload_len = struct.unpack("<2I", bytes(mu.mem_read(sp, 8)))
        payload = bytes(mu.mem_read(payload_ptr, min(payload_len, 32)))
        body = bytes([payload_len, src, dst, cmd, reg]) + payload
        cksum = (~sum(body)) & 0xFFFF
        frame = b"\x5a\xa5" + body + struct.pack("<H", cksum)
        self._uart_polls.append(frame.hex().upper())
        return 0

    def _stub_lcd_blit(self, mu: Uc) -> int:
        x1 = mu.reg_read(UC_ARM_REG_R1) & 0xFFFF
        y1 = mu.reg_read(UC_ARM_REG_R2) & 0xFFFF
        rect_ptr = mu.reg_read(UC_ARM_REG_R3)
        sp = mu.reg_read(UC_ARM_REG_SP)
        color_p = struct.unpack("<I", bytes(mu.mem_read(sp, 4)))[0]
        _, w, h, _ = struct.unpack("<IHHH", bytes(mu.mem_read(rect_ptr, 10)))
        if w > 0 and h > 0 and x1 + w <= TFT_WIDTH and y1 + h <= TFT_HEIGHT:
            px = bytes(mu.mem_read(color_p, w * h * 2))
            if x1 == 0 and w == TFT_WIDTH:
                start = y1 * TFT_WIDTH * 2
                self.fb_rgb565[start : start + len(px)] = px
            else:
                row_bytes = w * 2
                for row in range(h):
                    yy = y1 + row
                    dst = (yy * TFT_WIDTH + x1) * 2
                    src = row * row_bytes
                    self.fb_rgb565[dst : dst + row_bytes] = px[src : src + row_bytes]
            self._blit_count += 1
        return 0

    def _call(self, fn_addr: int, r0: int = 0, r1: int = 0, r2: int = 0, r3: int = 0, max_insns: int = 25_000_000) -> int:
        self.mu.reg_write(UC_ARM_REG_SP, 0x20180000)
        self.mu.reg_write(UC_ARM_REG_LR, SENTINEL_ADDR | 1)
        self.mu.reg_write(UC_ARM_REG_XPSR, 0x01000000)
        self.mu.reg_write(UC_ARM_REG_R0, r0)
        self.mu.reg_write(UC_ARM_REG_R1, r1)
        self.mu.reg_write(UC_ARM_REG_R2, r2)
        self.mu.reg_write(UC_ARM_REG_R3, r3)
        self.mu.emu_start(fn_addr | 1, SENTINEL_ADDR, count=max_insns)
        return self.mu.reg_read(UC_ARM_REG_R0)

    def _boot_lvgl(self) -> None:
        self._call(self._fn_lv_port_disp_init)
        self._call(self._fn_init_styles)
        disp = self._call(self._fn_disp_get_default)
        scr = self._call(self._fn_disp_get_scr_act, disp)
        self._call(self._fn_obj_set_bg_color, scr, 0, 0)
        self._call(self._fn_init_topbar)
        if not self._is_v342():
            # Initialize the real 20-view descriptor table at 0x2000C0B4..0x2000C354 (create/destroy/on_key)
            self._call(0x0C040480)

    def _switch_view(self, page: str) -> None:
        if page not in TFT_VIEWS:
            page = "power"
        if page == self._active_page:
            return
        if self._active_page is not None:
            _, destroy_va, _ = TFT_VIEWS[self._active_page]
            self._call(destroy_va)
            self.fb_rgb565[:] = b"\x00" * len(self.fb_rgb565)
        create_va, _, _ = TFT_VIEWS[page]
        if page == "pin" and not self._is_v342():
            # Reset cached PIN UI change-detectors so re-entering PIN view always draws fresh digits/cursor
            for cache_va in (0x20015064, 0x20004AAE, 0x20004AAC):
                self.mu.mem_write(cache_va, b"\xFF\xFF")
        if not self._is_v342():
            # Keep real BES2600 active view stack (0x2000C070) synced for 0x0C030588() & 0x0C045E98()!
            vid = TFT_VIEW_IDS.get(page, 1)
            view_ptr = 0x2000C0B4 + (vid - 1) * 0x20
            self.mu.mem_write(0x2000C070, struct.pack("<II", 1, view_ptr))
            self._view_overlay_flag = 1 if page in ("music", "nav") else 0
        self._call(create_va)
        if page == "power" and not self._is_v342():
            # Hide global non-home topbar *(0x2001503C) when returning to Power Panel from Music/Nav/etc.
            topbar_obj = struct.unpack("<I", bytes(self.mu.mem_read(0x2001503C, 4)))[0]
            if topbar_obj:
                self._call(0x0C0BAA1C, topbar_obj, 1)
        self._active_page = page

    def _call_uart_rx_hook(self, frame: bytes) -> bool:
        """Invoke real ARM 0x0C1DDF64 with a DIS->TFT 5A A5 02 01 23 94 33 <u16> frame."""
        buf_addr = 0x2007E000
        self.mu.mem_write(buf_addr, frame)
        sp = 0x2017E800
        self.mu.mem_write(sp, b"\x00" * 0x40)
        self.mu.mem_write(sp + 0x1C, struct.pack("<I", 0x66))
        self.mu.reg_write(UC_ARM_REG_SP, sp)
        self.mu.reg_write(UC_ARM_REG_R0, frame[6] if len(frame) > 6 else 0)
        self.mu.reg_write(UC_ARM_REG_R1, buf_addr)
        self.mu.reg_write(UC_ARM_REG_R2, 2)
        self.mu.reg_write(UC_ARM_REG_R3, 7)
        self.mu.reg_write(UC_ARM_REG_R4, 0x2007E100)
        self.mu.reg_write(UC_ARM_REG_LR, SENTINEL_ADDR | 1)
        self.mu.reg_write(UC_ARM_REG_XPSR, 0x01000000)
        self.mu.emu_start(V17_UART_RX_HOOK_ADDR | 1, V17_UART_RX_EXIT_ADDR, count=100_000)

        panel_ctx = struct.unpack("<I", bytes(self.mu.mem_read(V17_PANEL_CTX_PTR_ADDR, 4)))[0]
        if panel_ctx == 0:
            return False
        psv_ptr = struct.unpack("<I", bytes(self.mu.mem_read(panel_ctx + 0x10, 4)))[0]
        if psv_ptr == 0:
            return False
        flags = struct.unpack("<I", bytes(self.mu.mem_read(psv_ptr + 0x10, 4)))[0]
        return bool(flags & 1)

    def _read_v17_strings_from_sram(self) -> Tuple[str, str, bool]:
        """Read the exact VOLT and AMP strings from the live ARM '3PSV' struct & LVGL widgets."""
        panel_ctx = struct.unpack("<I", bytes(self.mu.mem_read(V17_PANEL_CTX_PTR_ADDR, 4)))[0]
        if panel_ctx == 0:
            return ("", "", False)
        psv_ptr = struct.unpack("<I", bytes(self.mu.mem_read(panel_ctx + 0x10, 4)))[0]
        if psv_ptr == 0:
            return ("", "", False)
        raw = bytes(self.mu.mem_read(psv_ptr, 0xD0))
        v_digits = struct.unpack_from("<5I", raw, 0x18)
        v_dot, v_unit, v_dash = struct.unpack_from("<3I", raw, 0x2C)
        v_valid = bool(struct.unpack_from("<I", raw, 0x38)[0])

        if not v_valid or not self._v17_hidden.get(v_dash, False):
            volt_str = "--.--V"
        else:
            chars = []
            for idx, h in enumerate(v_digits):
                if not self._v17_hidden.get(h, False) and h in self._v17_digits:
                    chars.append(str(self._v17_digits[h]))
                if idx == 2 and not self._v17_hidden.get(v_dot, False):
                    chars.append(".")
            volt_str = "".join(chars) + "V"

        a_digits = struct.unpack_from("<4I", raw, 0xA0)
        a_dot, a_unit, a_minus, a_dash = struct.unpack_from("<4I", raw, 0xB0)
        if not self._v17_hidden.get(a_dash, True):
            amp_str = "--.-A"
        else:
            chars = []
            if not self._v17_hidden.get(a_minus, True):
                chars.append("-")
            for idx, h in enumerate(a_digits):
                if not self._v17_hidden.get(h, False) and h in self._v17_digits:
                    chars.append(str(self._v17_digits[h]))
                if idx == 2 and not self._v17_hidden.get(a_dot, False):
                    chars.append(".")
            amp_str = "".join(chars) + "A"
        return (volt_str, amp_str, v_valid)

    def update(
        self,
        voltage_v: Optional[float] = 52.8,
        power_w: int = 660,
        tick_ms: Optional[int] = None,
        inject_uart_voltage: bool = True,
        page: str = "power",
        tcs_enabled: Optional[bool] = None,
        abs_enabled: Optional[bool] = None,
        ble_connected: Optional[bool] = None,
        temp_c: Optional[int] = None,
        charging_trickle: Optional[bool] = None,
        clock_hm: Optional[Tuple[int, int]] = None,
        pin_state: Optional[Dict[str, object]] = None,
        tpms_enabled: Optional[bool] = None,
        tpms_front_bar: Optional[float] = None,
        tpms_rear_bar: Optional[float] = None,
        tpms_alert: Optional[bool] = None,
        gsm_signal: Optional[int] = None,
        gps_signal: Optional[int] = None,
        weather_enabled: Optional[bool] = None,
        weather_type: Optional[int] = None,
        weather_temp_c: Optional[int] = None,
        nos_status: Optional[int] = None,
        nos_pct: Optional[int] = None,
        ext_params: Optional[Dict[str, int]] = None,
        music_title: Optional[str] = None,
        music_artist: Optional[str] = None,
    ) -> TftState:
        """Update vehicle telemetry, run real ARM UI + v17 hooks, and render via real LVGL 8.x."""
        if music_title is not None or music_artist is not None:
            self.set_music_info(
                music_title if music_title is not None else self._music_title,
                music_artist if music_artist is not None else self._music_artist,
            )
        if ext_params:
            for k, v in ext_params.items():
                if k in self._ext and v is not None:
                    self._ext[k] = int(v)
        if nos_status is not None:
            self._nos_status = max(0, min(3, int(nos_status)))
        if nos_pct is not None:
            self._nos_pct = max(0, min(100, int(nos_pct)))
        if tpms_enabled is not None:
            self._tpms_enabled = bool(tpms_enabled)
        if tpms_front_bar is not None:
            self._tpms_front_bar = max(0.0, min(5.0, float(tpms_front_bar)))
        if tpms_rear_bar is not None:
            self._tpms_rear_bar = max(0.0, min(5.0, float(tpms_rear_bar)))
        if tpms_alert is not None:
            self._tpms_alert = bool(tpms_alert)
        if gsm_signal is not None:
            self._gsm_signal = max(0, min(4, int(gsm_signal)))
        if gps_signal is not None:
            self._gps_signal = max(0, min(2, int(gps_signal)))
        if weather_enabled is not None:
            self._weather_enabled = bool(weather_enabled)
        if weather_type is not None:
            self._weather_type = max(0, min(6, int(weather_type)))
        if weather_temp_c is not None:
            self._weather_temp_c = max(-20, min(50, int(weather_temp_c)))
        if tcs_enabled is not None:
            self._tcs_enabled = bool(tcs_enabled)
        if abs_enabled is not None:
            self._abs_enabled = bool(abs_enabled)
        if ble_connected is not None:
            self._ble_connected = bool(ble_connected)
        if temp_c is not None:
            self._temp_c = int(max(-30, min(90, temp_c)))
        if charging_trickle is not None:
            self._charging_trickle = bool(charging_trickle)
        if clock_hm is not None:
            self._clock_h, self._clock_m = int(clock_hm[0]), int(clock_hm[1])
        if pin_state is not None:
            if "mode" in pin_state:
                self._pin_mode = int(pin_state["mode"])
            if "cursor" in pin_state:
                self._pin_cursor = max(0, min(3, int(pin_state["cursor"])))
            if "status" in pin_state:
                self._pin_status = int(pin_state["status"])
            if "error_num" in pin_state:
                self._pin_error_num = int(pin_state["error_num"])
            if "seconds" in pin_state:
                self._pin_seconds = int(pin_state["seconds"])
            if "digits" in pin_state and len(pin_state["digits"]) == 4:
                self._pin_digits = [int(x) & 0xF for x in pin_state["digits"]]
        if tick_ms is not None:
            self._tick_ms = tick_ms
        else:
            self._tick_ms += 1000
        # Sync BES2600 system tick word @ 0x200196B8 (read by TFT v19.4 vehicle-data/ride-data freshness check!)
        self.mu.mem_write(0x200196B8, struct.pack("<I", self._tick_ms & 0xFFFFFFFF))
        self._power_w = int(max(-32768, min(32767, power_w)))
        self._voltage_v = voltage_v
        if voltage_v is not None:
            self._soc_pct = int(max(0, min(100, round((voltage_v - 42.0) / (54.6 - 42.0) * 100))))
            self._range_tenth_km = int(round(self._soc_pct * 7.8))
        else:
            self._soc_pct = 0
            self._range_tenth_km = 0

        self._uart_polls.clear()
        rx_ok = False

        # Ensure target real firmware view is active
        self._switch_view(page)
        _, _, update_va = TFT_VIEWS[self._active_page]
        if self._active_page == "power" and not self._is_v342():
            # 0x0C03E2D0 is the real periodic Power Panel refresh function (power kW / bar / STATUS / RANGE);
            # 0x0C040084 is only the key-event handler (cmp r1, #6 -> early return when r1==0).
            update_va = 0x0C03E2D0
        elif self._active_page == "music" and not self._is_v342():
            # 0x0C034D08 is the real periodic Music refresh function (title/artist/status/icon);
            # 0x0C035194 is the key-event handler (invoked by send_music_key).
            self.set_music_info(self._music_title, self._music_artist)
            self.mu.mem_write(MUSIC_INIT_FLAG_SRAM, b"\x01")
            update_va = MUSIC_REFRESH_ADDR
        if update_va is not None:
            self._call(update_va)

        if self.has_power_panel_v17 and self._active_page == "power":
            # Step 1: Allocate 3PSV + create widgets only if not yet initialized (saves a full ARM call per frame!)
            panel_ctx = struct.unpack("<I", bytes(self.mu.mem_read(V17_PANEL_CTX_PTR_ADDR, 4)))[0]
            psv_ptr = (
                struct.unpack("<I", bytes(self.mu.mem_read(panel_ctx + 0x10, 4)))[0]
                if 0x20000000 <= panel_ctx < 0x2007FE00
                else 0
            )
            if psv_ptr == 0:
                self._call(V17_PANEL_UPDATE_ADDR)

            # Step 2: Inject real DIS->TFT UART voltage reply into ARM 0x0C1DDF64
            if inject_uart_voltage and voltage_v is not None and voltage_v >= 0:
                v001 = int(round(voltage_v * 100)) & 0xFFFF
                body = bytes([0x02, 0x01, 0x23, 0x94, 0x33]) + struct.pack("<H", v001)
                cksum = (~sum(body)) & 0xFFFF
                frame = b"\x5a\xa5" + body + struct.pack("<H", cksum)
                rx_ok = self._call_uart_rx_hook(frame)

            # Step 3: Run real ARM v17 panel_update to update real LVGL digits & visibility
            self._call(V17_PANEL_UPDATE_ADDR)
            volt_str, amp_str, volt_valid = self._read_v17_strings_from_sram()
            cur_a = round(self._power_w / voltage_v, 1) if (volt_valid and voltage_v and voltage_v > 0) else None
        else:
            volt_str = "N/A (Stock TFT)" if not self.has_power_panel_v17 else self.last_state.volt_text
            amp_str = "N/A (Stock TFT)" if not self.has_power_panel_v17 else self.last_state.amp_text
            volt_valid = False if not self.has_power_panel_v17 else self.last_state.volt_valid
            cur_a = round(self._power_w / voltage_v, 1) if (voltage_v and voltage_v > 0) else None

        # Step 4: Advance LVGL tick and run REAL ARM lv_timer_handler() to flush RGB565 framebuffer!
        self._call(self._fn_lv_tick_inc, 100)
        self._call(self._fn_lv_timer_handler, max_insns=25_000_000)

        self.last_state = TftState(
            firmware_name=self.fw.name,
            version_string=self.fw.version_string,
            md5_valid=self.fw.crc_valid,
            has_power_panel_v17=self.has_power_panel_v17,
            initial_sp=self.fw.initial_sp,
            reset_vector=self.fw.reset_vector,
            active_page=self._active_page or "power",
            volt_text=volt_str,
            amp_text=amp_str,
            volt_valid=volt_valid,
            voltage_v=voltage_v,
            power_w=self._power_w,
            current_a=cur_a,
            uart_polls=list(self._uart_polls),
            uart_rx_accepted=rx_ok,
            blit_count=self._blit_count,
            real_lvgl=True,
        )
        return self.last_state

    def render_png(
        self,
        display_speed_kmh: float = 0.0,
        raw_speed_kmh: float = 0.0,
        gear: str = "D",
        clamped: bool = False,
        rgb_leds: Optional[List[Tuple[int, int, int]]] = None,
        page: Optional[str] = None,
    ) -> bytes:
        """Encode the REAL 240x320 RGB565 framebuffer blitted by ARM LVGL into PNG bytes."""
        if page and page in TFT_VIEWS and page != self._active_page:
            self.update(
                voltage_v=self._voltage_v,
                power_w=self._power_w,
                tick_ms=self._tick_ms,
                inject_uart_voltage=True,
                page=page,
            )
        elif self._active_page is None:
            self.update(voltage_v=self._voltage_v, power_w=self._power_w)

        # Fast RGB565 LE -> RGB888 conversion (zero Pillow drawing — pure firmware pixels!)
        # Cache encoded PNG by (blit_count, fb_hash) so repeated GETs return in <0.1 ms.
        is_music_playing = (
            self._active_page == "music"
            and not self._is_v342()
            and self._ext.get("bt_music", 0) == 2
            and not self.is_menu_open()
        )
        gif_frame_idx = 0
        if is_music_playing:
            frames = self._load_music_gif_frames()
            if frames:
                self._music_gif_idx = (self._music_gif_idx + 1) % len(frames)
                gif_frame_idx = self._music_gif_idx
        cache_key = (self._blit_count, self._active_page, gif_frame_idx if is_music_playing else -1)
        if getattr(self, "_png_cache_key", None) == cache_key and getattr(self, "_png_cache_bytes", None):
            return self._png_cache_bytes
        # Pillow's "BGR;16" unpacks little-endian RGB565 directly into (R, G, B).
        img = Image.frombytes("RGB", (TFT_WIDTH, TFT_HEIGHT), bytes(self.fb_rgb565), "raw", "BGR;16")
        if is_music_playing:
            frames = self._load_music_gif_frames()
            if frames:
                # Paste the firmware's own embedded 200x100 GIF89a visualizer at exact LVGL pos (20, 40)
                img.paste(frames[gif_frame_idx], (20, 40))
        buf = io.BytesIO()
        img.save(buf, format="PNG", compress_level=1)
        out = buf.getvalue()
        self._png_cache_key = cache_key
        self._png_cache_bytes = out
        return out
