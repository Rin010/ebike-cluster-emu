"""FastAPI server exposing real-ARM DIS & TFT emulation over REST API + Web UI."""
from __future__ import annotations

import asyncio
import base64
import struct
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from ..dis_emu import DisEmulator
from ..dis_ops import DisOperations
from ..firmware import (
    DEFAULT_ASSETS_DIR,
    FirmwareImage,
    discover_assets,
    inspect_firmware_fast,
    load_firmware,
    tea_encrypt,
)
from ..tft_emu import TFT_VIEWS, TftEmulator

WEB_DIR = Path(__file__).parent


class TelemetryReq(BaseModel):
    raw_speed_kmh: float = 23.0
    push_mode: bool = False
    gear_parking: bool = False
    ride_mode: int = 2
    voltage_v: Optional[float] = 52.8
    power_w: int = 660
    inject_uart_voltage: bool = True
    tft_page: str = "power"


class LoadFirmwareReq(BaseModel):
    name: str
    boot: bool = False
    boot_ms: int = 2500


class BleFrameReq(BaseModel):
    hex_frame: str


class F7Req(BaseModel):
    enable: bool


class F1Req(BaseModel):
    p_mode: int = 2
    p_hz: int = 2
    p_c1: str = "#00ff88"
    p_c2: str = "#0088ff"
    r_mode: int = 4
    r_hz: int = 4
    r_c1: str = "#00ccff"
    r_c2: str = "#ff0088"


class CarTypeReq(BaseModel):
    sn_prefix: str = "0WDA"


class IapTestReq(BaseModel):
    target_name: str


class ConsoleReq(BaseModel):
    text: str


class ButtonReq(BaseModel):
    button: str
    action: str = "press"  # "press", "long_press", "down", "up"


class PhysicalKeyReq(BaseModel):
    key: str       # "multifunction" | "power" | "plus" | "minus" | "custom" | "beam" | "pass" | "turn_left" | "turn_center" | "turn_right" | "hazard" | "horn" | "brake"
    gesture: str = "click"  # "click" | "double" | "triple" | "long" | "down" | "up"


class GpioKeyReq(BaseModel):
    key: str
    pressed: bool


# Real ACM32F403 hardware GPIO pins (identical on MZMIX2024 @ 0x5C0EC & FZ1_60 @ 0x5BEB4)
MZMIX2024_GPIO_KEYS: Dict[str, int] = {
    "power":         0x0302,  # key[0]  GPIOD[2]  AUTO / Power / Custom
    "low_beam":      0x030A,  # key[1]  GPIOD[10] Low Beam switch
    "pass":          0x0504,  # key[2]  GPIOF[4]  PASS flash
    "turn_left":     0x0408,  # key[3]  GPIOE[8]  Left Turn
    "turn_right":    0x030B,  # key[4]  GPIOD[11] Right Turn
    "hazard":        0x0102,  # key[5]  GPIOB[2]  Hazard switch
    "turn_center":   0x0407,  # key[6]  GPIOE[7]  Turn Center/Cancel
    "plus":          0x0303,  # key[7]  GPIOD[3]  + key
    "minus":         0x030C,  # key[8]  GPIOD[12] - key
    "multifunction": 0x0502,  # key[9]  GPIOF[2]  Multifunction / Menu key
    "auto_lamp":     0x0305,  # key[10] GPIOD[5]  Auto lamp switch
    "high_beam":     0x0400,  # key[11] GPIOE[0]  High Beam switch
}

# Per-family live FreeRTOS SRAM & indicator PWM channel map
LIVE_RTOS_CFG: Dict[str, Dict[str, Any]] = {
    "MZMIX2024": {
        "fsm_va": 0x2000BB71,
        "unlock_va": 0x20013981,
        "lock_va": 0x200139A1,
        "side_va": 0x20004E90,
        "seglcd_ram": 0x2000CDF4,
        "pwm": {
            "left_turn": 0x02484901,
            "right_turn": 0x02784F01,
            "abs": 0x01E83D01,
            "low_power": 0x02584B01,
            "obd": 0x02604C01,
            "ready": 0x02684D01,
            "low_beam": 0x02504A01,
            "high_beam": 0x02384701,
            "backlight": 0x02204401,
            "charge": 0x02304601,
        },
    },
    "FZ1_60": {
        "fsm_va": 0x20009EB9,
        "unlock_va": 0x20011BA5,
        "lock_va": 0x20011BC5,
        "side_va": 0x20003430,
        "seglcd_ram": 0x2000B15C,
        "pwm": {
            "left_turn": 0x02684D01,
            "right_turn": 0x02985301,
            "abs": 0x02084101,
            "low_power": 0x02784F01,
            "obd": 0x02805001,
            "ready": 0x02885101,
            "low_beam": 0x02704E01,
            "high_beam": 0x02584B01,
            "backlight": 0x02404801,
            "charge": 0x02504A01,
        },
    },
}


class SensorReq(BaseModel):
    kickstand_down: Optional[bool] = None
    seat_occupied: Optional[bool] = None
    seat_interlock_enabled: Optional[bool] = None
    head_locked: Optional[bool] = None
    charger_state: Optional[str] = None     # "unplugged" | "charging" | "trickle" | "full"
    ambient_lux: Optional[int] = None       # 0..1000
    auto_headlight: Optional[bool] = None
    imu_state: Optional[str] = None         # "upright" | "fall" | "shock"
    battery_temp_c: Optional[int] = None    # -20..75
    fault_active: Optional[bool] = None
    ble_connected: Optional[bool] = None
    tcs_enabled: Optional[bool] = None
    abs_enabled: Optional[bool] = None
    tpms_enabled: Optional[bool] = None
    tpms_front_bar: Optional[float] = None
    tpms_rear_bar: Optional[float] = None
    tpms_alert: Optional[bool] = None
    gsm_signal: Optional[int] = None        # 0..4
    gps_signal: Optional[int] = None        # 0..2
    weather_enabled: Optional[bool] = None
    weather_type: Optional[int] = None      # 0..6
    weather_temp_c: Optional[int] = None    # -20..50
    nos_status: Optional[int] = None        # 0=off, 1=disabled, 2=ready, 3=boosting
    nos_pct: Optional[int] = None           # 0..100
    ext_params: Optional[Dict[str, int]] = None  # Extended ECU/BMS/T-Box/Navi/Peripheral params
    action: Optional[str] = None            # "nfc_power" | "nfc_seat" | "incoming_call" | "hangup_call"


class MusicReq(BaseModel):
    action: Optional[str] = None            # "play_pause" | "next" | "prev" | "vol_up" | "vol_down" | "connect" | "disconnect" | "exit" | "set_track"
    title: Optional[str] = None
    artist: Optional[str] = None
    connected: Optional[bool] = None
    volume: Optional[int] = None
    open_page: bool = True


MUSIC_PLAYLIST: List[Tuple[str, str]] = [
    ("夜曲 Nocturne", "周杰伦"),
    ("Night Ride", "Synthwave FM"),
    ("晴天 Sunny Day", "周杰伦"),
    ("Electric Breeze", "City Pop 80s"),
    ("稻香 Rice Field", "周杰伦"),
]


def _parse_hex_color(hex_str: str) -> bytes:
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Invalid RGB color: {hex_str}")
    return bytes.fromhex(s)


class EmulatorSession:
    """Thread-safe container holding active DIS + TFT emulator instances & live telemetry."""

    def __init__(self, assets_dir: Optional[Path] = None, upload_dir: Optional[Path] = None, live_rtos: bool = False):
        self.lock = threading.RLock()
        self.assets_dir = assets_dir or DEFAULT_ASSETS_DIR
        self.upload_dir = upload_dir or (Path.cwd() / ".uploaded_fw")
        self.custom_assets: Dict[str, Path] = {}

        self.dis_emu: Optional[DisEmulator] = None
        self.dis_eval_emu: Optional[DisEmulator] = None
        self.dis_ops: Optional[DisOperations] = None
        self.dis_booted: bool = False
        self.tft_emu: Optional[TftEmulator] = None

        # Continuous live FreeRTOS hardware-signal closed-loop engine
        self.rtos_live: bool = False
        self._rtos_stop = threading.Event()
        self._rtos_thread: Optional[threading.Thread] = None
        self._rtos_uart_cursor: int = 0
        self._rtos_log_cursor: int = 0
        self._power_hold_start_ms: Optional[int] = None
        self._power_long_fired: bool = False
        self._power_last_release_ms: int = -10000
        self._custom_hold_start_ms: Optional[int] = None
        self._custom_long_fired: bool = False
        self._gpio_press_sim_ms: Dict[int, int] = {}
        self._gpio_pending_release: Dict[int, int] = {}
        self._non_rtos_down_at: Dict[str, float] = {}
        self._non_rtos_mf_clicks: int = 0
        self._non_rtos_mf_timer: Optional[threading.Timer] = None
        self._non_rtos_pwr_last_up: float = 0.0
        self.tft_rev: int = 1
        self._live_uart_recent: List[str] = []

        # Live vehicle telemetry state
        self.raw_speed_kmh: float = 23.0
        self.push_mode: bool = False
        self.gear_parking: bool = False
        self.ride_mode: int = 2
        self.voltage_v: Optional[float] = 52.8
        self.power_w: int = 660
        self.inject_uart_voltage: bool = True
        self.tft_page: str = "power"
        self.last_speed_eval: Dict[str, Any] = {}
        self.last_seglcd: Dict[str, Any] = {}
        self.odo_km: float = 3688.0
        self.ble_history: List[Dict[str, str]] = []
        self._start_wall = time.monotonic()

        # Physical handlebar button & switch states
        self.power_on: bool = True
        self.turn_signal: str = "off"   # "left" | "off" | "right"
        self.hazard: bool = False
        self.low_beam: bool = True
        self.high_beam: bool = False
        self.pass_beam: bool = False
        self.horn_active: bool = False
        self.cruise: bool = False
        self.brake_active: bool = False
        self.seat_open: bool = False
        self.tcs_enabled: bool = True
        self.abs_enabled: bool = True
        self.media_connected: bool = True
        self.media_playing: bool = False
        self.media_volume: int = 60
        self.media_track_idx: int = 0
        self.media_title: str = MUSIC_PLAYLIST[0][0]
        self.media_artist: str = MUSIC_PLAYLIST[0][1]
        self.media_last_avrcp: str = ""
        self._pre_brake_power: int = 660
        self.key_events: List[Dict[str, str]] = []

        # Original scooter hardware sensors (DIS + TFT)
        self.kickstand_down: bool = False       # SIDE FILTER3 side-stand sensor
        self.seat_occupied: bool = True         # seat_ad_raw_val 坐垫驻车联动 cushion sensor
        self.seat_interlock_enabled: bool = True       # 坐垫驻车联动 seat/kickstand safety interlock
        self.head_locked: bool = False          # mid_head_lock electronic steering lock
        self.charger_state: str = "unplugged"   # bfg_bool_charger_in: unplugged/charging/trickle/full
        self.ambient_lux: int = 800             # visble_ad_raw_val ambient light sensor (0..1000)
        self.auto_headlight: bool = True        # Auto low-beam from ALS
        self.imu_state: str = "upright"         # LSM6DSX/QMI8658A: upright/fall/shock
        self.battery_temp_c: int = 25           # BMS battery temperature (-20..75 C; Manual p.11: >40C high, <5C low)
        self.reverse_mode: bool = False         # Manual p.11 & p.14: Hold Cruise key -> R (Reverse mode)
        self.fault_active: bool = False         # OBD / vehicle malfunction state
        self.ble_connected: bool = True         # ecu_inf_bool_ble Bluetooth link
        self.tpms_enabled: bool = False         # Bluetooth TPMS sensor enable
        self.tpms_front_bar: float = 1.8        # Front tire pressure (bar)
        self.tpms_rear_bar: float = 2.2         # Rear tire pressure (bar)
        self.tpms_alert: bool = False           # TPMS pressure alarm
        self.gsm_signal: int = 4                # 4G/GSM signal bars (0..4)
        self.gps_signal: int = 2                # GPS satellite signal (0=off, 1=weak, 2=strong)
        self.weather_enabled: bool = True       # Weather widget visible
        self.weather_type: int = 1              # 1=晴 2=多云 3=阴 4=雨 5=雷阵雨 6=雪
        self.weather_temp_c: int = 23           # Outdoor weather temperature (C)
        self.nos_status: int = 2                # 0=隐藏, 1=DISABLED, 2=READY, 3=BOOSTING
        self.nos_pct: float = 100.0             # 0..100% nitrogen remaining
        self.ext_params: Dict[str, int] = {
            "ramp_assist": 0, "hdc_status": 0, "repair_mode": 0,
            "energy_recover": 1, "power_limit": 0, "max_pos_power": 1500, "max_neg_power": 500,
            "bat2_soc": 0, "bat3_soc": 0, "bat3_in_use": 0, "lead_acid": 0,
            "abnormal_charger": 0,
            "bt_unlock": 1, "navi_status": 0, "navi_icon": 2,
            "navi_step_m": 200, "navi_rem_m": 3800, "navi_rem_s": 540, "navi_total_m": 5000,
            "navi_lights": 2, "calling_sec": 0,
            "remote_on_cd": 0, "shutdown_cd": 0, "seat_open_sec": 0,
            "weather_warn": 0, "festival_egg": 0,
            "nfc_learn_status": 0, "nfc_learn_cd": 0,
            "head_lock_disabled": 0,
            "boot_anim_mode": 0, "wallpaper_status": 0, "upgrade_status": 0, "upgrade_progress": 0,
            "unit_eu": 0, "handle_tip": 0, "pin_forbid_sec": 0, "hw_volt": 48,
        }
        self.incoming_call: bool = False        # BES2600 HFP incoming call state
        self.last_hw_pwm: Dict[str, int] = {}

        # Real PIN-lock state (driven by physical +/- and Power/Custom keys on TFT 'pin' screen)
        self.pin_target: List[int] = [1, 2, 3, 4]  # Default demo PIN: 1234
        self.pin_mode: int = 1                     # 1=开机密码, 6=座桶密码
        self.pin_cursor: int = 0                   # 0..3
        self.pin_digits: List[int] = [0, 0xB, 0xB, 0xB]
        self.pin_status: int = 0                   # 0=entering, 1=error
        self.pin_error_num: int = 0
        self.pin_seconds: int = 30

        self._prefer_fz1_stealth: bool = bool(live_rtos)
        self._load_defaults()
        if live_rtos:
            self.start_live_rtos()

    def catalog(self) -> Dict[str, Dict[str, Any]]:
        found = discover_assets(self.assets_dir)
        found.update(self.custom_assets)
        out: Dict[str, Dict[str, Any]] = {}
        for name, path in found.items():
            try:
                out[name] = inspect_firmware_fast(path)
            except Exception as exc:
                out[name] = {"name": name, "kind": "ERR", "error": str(exc), "path": str(path)}
        return out

    def _resolve_path(self, name: str) -> Path:
        if name in self.custom_assets:
            return self.custom_assets[name]
        found = discover_assets(self.assets_dir)
        if name in found:
            return found[name]
        raise FileNotFoundError(f"Firmware not found: {name}")

    def _load_defaults(self) -> None:
        found = discover_assets(self.assets_dir)
        if self._prefer_fz1_stealth:
            dis_prefs = (
                "FZ1_60_DIS_Z0GECLB26AGC8057_0F11_StealthMod_v14_TFT_R4_blueEncrypt.bin",
                "DIS_v601_v4_Lighting_BLE_v14_Settings_TFT_R4_blueEncrypt.bin",
                "DIS_v601_v4_Lighting_BLE_v14_Settings_blueEncrypt.bin",
            )
            tft_prefs = (
                "FZ1_60_TFT_Z019CYX26A3C4327_0155_StealthMod_v19_4_blueEncrypt.bin",
                "TFT_Z019CYX25E8C8297_v341_practical_v19_4_blueEncrypt.bin",
                "TFT_Z019CYX25E8C8297_v341_power_panel_v17_blueEncrypt.bin",
                "TFT_Z019CYX25E8C8297_v341_blueEncrypt.bin",
            )
        else:
            dis_prefs = (
                "DIS_v601_v4_Lighting_BLE_v14_Settings_TFT_R4_blueEncrypt.bin",
                "DIS_v601_v4_Lighting_BLE_v14_Settings_blueEncrypt.bin",
            )
            tft_prefs = (
                "TFT_Z019CYX25E8C8297_v341_practical_v19_4_blueEncrypt.bin",
                "TFT_Z019CYX25E8C8297_v341_power_panel_v17_blueEncrypt.bin",
                "TFT_Z019CYX25E8C8297_v341_blueEncrypt.bin",
            )
        default_dis = next(
            (k for k in dis_prefs if k in found),
            next((k for k in found if "Lighting_BLE_v14" in k), next((k for k in found if k.startswith("DIS_") or "_DIS_" in k), None)),
        )
        default_tft = next(
            (k for k in tft_prefs if k in found),
            next((k for k in found if "TFT" in k), None),
        )
        if default_dis:
            self.load_dis(default_dis, boot=False)
        if default_tft:
            self.load_tft(default_tft)

    def _reset_stealth_on_power_on(self) -> None:
        """Simulate real BES2600 cold power-on: StealthMod always boots into Stealth ON (stock layout + 25 km/h cap)."""
        if self.tft_emu is not None and "StealthMod" in self.tft_emu.fw.name:
            # Re-instantiate TFT from clean SRAM so g_mod_active=0 (100% stock layout)
            self.tft_emu = TftEmulator(self.tft_emu.fw)
            self.tft_rev += 1
        if self.dis_ops is not None and self.dis_ops.profile.has_lighting_v14 and "StealthMod" in self.dis_ops.emu.fw.name:
            self.dis_ops.emu.uc.mem_write(0x2002FBB4, b"\x00\x00\x00\x00")
            if self.dis_emu is not None:
                self.dis_emu.uc.mem_write(0x2002FBB4, b"\x00\x00\x00\x00")

    def stop_live_rtos(self) -> None:
        self._rtos_stop.set()
        if self._rtos_thread is not None and self._rtos_thread.is_alive():
            self._rtos_thread.join(timeout=1.0)
        self._rtos_thread = None
        self.rtos_live = False

    def _mirror_v14_config_to_live(self) -> None:
        """Mirror BLE F1 lighting & F7 unlock SRAM state from sandboxed dis_eval_emu into live FreeRTOS dis_emu."""
        if (
            self.dis_emu is None
            or self.dis_eval_emu is None
            or self.dis_ops is None
            or not self.dis_ops.profile.has_lighting_v14
        ):
            return
        # F1 config (0x2002FB94..0x2002FBB3) + F7 unlock flag (0x2002FBB4..0x2002FBB7)
        cfg_blob = bytes(self.dis_eval_emu.uc.mem_read(0x2002FB94, 0x20))
        if any(cfg_blob):
            self.dis_emu.uc.mem_write(0x2002FB94, cfg_blob)
        f7_word = bytes(self.dis_eval_emu.uc.mem_read(0x2002FBB4, 4))
        self.dis_emu.uc.mem_write(0x2002FBB4, f7_word)

    def _live_rtos_cfg(self) -> Optional[Dict[str, Any]]:
        if self.dis_ops is None:
            return None
        return LIVE_RTOS_CFG.get(self.dis_ops.profile.family)

    def start_live_rtos(self) -> Dict[str, Any]:
        """Boot ACM32F403 DIS FreeRTOS and start continuous real-time GPIO/ADC/UART closed-loop execution."""
        self.stop_live_rtos()
        with self.lock:
            if self.dis_emu is None or self.dis_ops is None:
                raise ValueError("No DIS firmware loaded")
            cfg = self._live_rtos_cfg()
            if cfg is None:
                return self.snapshot()
            # Always boot live RTOS from a clean DisEmulator instance so prior faults never linger
            self.dis_emu = DisEmulator(self.dis_emu.fw)
            self.dis_emu.use_virtual_bus = True
            self._gpio_press_sim_ms.clear()
            self._gpio_pending_release.clear()
            self._sync_rtos_sensors()
            self.dis_emu.step_ms(1600)
            self.dis_booted = True
            self._mirror_v14_config_to_live()
            # Trigger natural main_task unlock -> STATE_POWER_ON (1)
            # Step 2100ms so native boot sweep + 2000ms startup park timer finish cleanly (~2.5s wall time)
            fsm = self.dis_emu.uc.mem_read(cfg["fsm_va"], 1)[0]
            if fsm in (0, 2, 3):
                self.dis_emu.uc.mem_write(cfg["unlock_va"], b"\x01")
                self._sync_rtos_sensors()
                self.dis_emu.step_ms(2100)
            self._rtos_uart_cursor = self.dis_emu.live_uart_seq
            self._rtos_log_cursor = len(self.dis_emu.log_buffer)
            self.power_on = True
            self.rtos_live = True
            self.last_seglcd = self._read_live_seglcd()
            self._rtos_stop.clear()
            self._rtos_thread = threading.Thread(target=self._rtos_worker, name="dis-freertos", daemon=True)
            self._rtos_thread.start()
            return self.snapshot()

    def _read_live_seglcd(self) -> Dict[str, Any]:
        """Read & decode the raw 20-byte /dev/i2c0 @ 0x38 SegLCD RAM straight from live running FreeRTOS!"""
        if self.dis_emu is None or self.dis_ops is None:
            return {"supported": False}
        ram = self.dis_emu.read_live_seglcd_ram()
        if ram is None:
            return self.last_seglcd
        decoded = DisOperations._decode_seglcd_ram(ram)
        ram_va = (
            0x2000CDF4 if self.dis_ops.profile.family == "MZMIX2024"
            else (0x2000B15C if self.dis_ops.profile.family == "FZ1_60" else 0x2000B0B4)
        )
        decoded.update({
            "supported": True,
            "live_rtos": True,
            "family": self.dis_ops.profile.family,
            "bus": "/dev/i2c0",
            "i2c_addr": "0x38",
            "ram_addr": f"{ram_va:#010x}",
        })
        return decoded

    def _sync_rtos_sensors(self) -> None:
        """Push hardware sensor levels & Virtual Vehicle Bus (ECU/BMS/RTC/BLE) into live ACM32F403 FreeRTOS."""
        if self.dis_emu is None:
            return
        v = self.voltage_v if self.voltage_v is not None else 0.0
        # ch2 = ACC/battery ADC (2800 @ 52.8V; >1000 keeps battery healthy)
        self.dis_emu.adc_channels[2] = max(0, min(4095, int(round((v / 52.8) * 2800))))
        # ch4 = charger ADC
        self.dis_emu.adc_channels[4] = 2800 if self.charger_state != "unplugged" else 0
        # ch8 = seat occupancy ADC
        self.dis_emu.adc_channels[8] = 2600 if self.seat_occupied else 200
        # ch9 / ch12 = ambient light sensor ADC (visble_ad_raw_val)
        als_adc = max(50, min(4095, int(round((self.ambient_lux / 1000.0) * 3500))))
        self.dis_emu.adc_channels[9] = als_adc
        self.dis_emu.adc_channels[12] = als_adc
        # SIDE FILTER3 bitmask bit 2 (read by 0x111DC(2))
        cfg = self._live_rtos_cfg()
        if cfg is not None:
            side_va = cfg["side_va"]
            cur_side = struct.unpack("<I", self.dis_emu.uc.mem_read(side_va, 4))[0]
            cur_side = (cur_side | (1 << 2)) if self.kickstand_down else (cur_side & ~(1 << 2))
            self.dis_emu.uc.mem_write(side_va, struct.pack("<I", cur_side))

        # Populate Virtual Vehicle Bus (31-byte ECU CAN frame + BMS + RTC + BLE)
        interlock = self._safety_interlock_reason() is not None
        soc_pct = int(max(0, min(100, round((v - 42.0) / (54.6 - 42.0) * 100)))) if self.voltage_v is not None else 0
        utc_tm = time.gmtime()
        self.dis_emu.virtual_bus.update({
            "ecu_online": True,
            "raw_speed_kmh": 0.0 if (self.gear_parking or interlock) else float(self.raw_speed_kmh),
            "ride_mode": int(self.ride_mode),
            "gear_parking": bool(self.gear_parking or interlock),
            "push_mode": bool((self.push_mode or self.reverse_mode) and not interlock),
            "cruise": bool(self.cruise and not self.gear_parking and not interlock and not self.brake_active),
            "regen": bool((self.brake_active and self.raw_speed_kmh > 2.0) or self.power_w < -20),
            "soc_pct": soc_pct,
            "charging": self.charger_state in ("charging", "trickle", "full"),
            "high_temp": self.battery_temp_c > 40,
            "low_temp": self.battery_temp_c < 5,
            "malfunction": bool(self.fault_active or self.imu_state == "fall"),
            "ble_connected": bool(self.ble_connected),
            "odo_km": float(self.odo_km),
            "rtc_hour_utc": utc_tm.tm_hour,
            "rtc_min": utc_tm.tm_min,
        })
        self.dis_emu.sync_virtual_bus_sram()

    def _rtos_worker(self) -> None:
        """Continuously steps the real ACM32F403 FreeRTOS kernel at 1.0x realtime and bridges UART/key events to TFT."""
        while not self._rtos_stop.is_set():
            t_slice = time.monotonic()
            try:
                with self.lock:
                    if not self.rtos_live or self.dis_emu is None:
                        break
                    self._sync_rtos_sensors()
                    self.dis_emu.step_ms(10)
                    # Check power-key & cruise/reverse-key long-press duration (>= 600ms simulated)
                    if self._power_hold_start_ms is not None and not self._power_long_fired:
                        if (self.dis_emu.sim_time_ms - self._power_hold_start_ms) >= 600:
                            self._power_long_fired = True
                            self._on_rtos_power_gesture("long")
                    if self._custom_hold_start_ms is not None and not self._custom_long_fired:
                        if (self.dis_emu.sim_time_ms - self._custom_hold_start_ms) >= 600:
                            self._custom_long_fired = True
                            self.handle_physical_key("custom", "long")
                    self._drain_rtos_events()
            except Exception as exc:
                self.key_events.append({
                    "time": time.strftime("%H:%M:%S"),
                    "button": "rtos",
                    "action": "err",
                    "detail": f"RTOS step warning: {exc}",
                })
                self.rtos_live = False
                break
            elapsed = time.monotonic() - t_slice
            time.sleep(max(0.001, 0.010 - elapsed))

    def _drain_rtos_events(self) -> None:
        """Bridge real ACM32F403 UART TX packets (01->23) & debounced mid_key events to BES2600 TFT."""
        if self.dis_emu is None:
            return
        tft_dirty = False
        # 1. Real DIS -> TFT UART TX frames captured from ARM uart_tx_frame (monotonic seq prevents ring-buffer freeze!)
        new_tx = [pkt for pkt in self.dis_emu.live_uart_tx if int(pkt.get("seq", 0)) > self._rtos_uart_cursor]
        if new_tx:
            self._rtos_uart_cursor = int(new_tx[-1]["seq"])
            for pkt in new_tx:
                idx = pkt["idx"]
                pay_hex = pkt["payload_hex"]
                if idx != 0x24:
                    self._live_uart_recent.append(f"01->23 cmd={pkt['cmd']:02X} idx={idx:02X} {pay_hex}")
                    self._live_uart_recent = self._live_uart_recent[-16:]
                # Real Multifunction Key packet: cmd=03 idx=61, u16 LE bits [8:6] = menu key (1/2/3/6)!
                if pkt["cmd"] == 0x03 and idx == 0x61 and len(pay_hex) >= 4:
                    val = int.from_bytes(bytes.fromhex(pay_hex[:4]), "little")
                    menu_code = (val >> 6) & 0x07
                    if menu_code in (1, 2, 3, 6):
                        gmap = {1: "click", 2: "double", 3: "triple", 6: "long"}
                        self._apply_multifunction_from_uart(gmap[menu_code], menu_code)
                        tft_dirty = True

        # 2. Real ACM32F403 mid_key debounced key events from RTT log (key click 7/8 = +/- keys, key 3/4/5/6 = turns)
        logs = self.dis_emu.log_buffer
        if self._rtos_log_cursor < len(logs):
            new_logs = logs[self._rtos_log_cursor :]
            self._rtos_log_cursor = len(logs)
            for line in new_logs:
                if "key click 7" in line:
                    self._apply_plus_minus_from_rtos(+1)
                    tft_dirty = True
                elif "key click 8" in line:
                    self._apply_plus_minus_from_rtos(-1)
                    tft_dirty = True
                elif "2 switch 1." in line:
                    self.power_on = True
                    self.head_locked = False
                    self._record_ev("rtos:fsm", "power_on", "ACM32F403 main_task 原生切换: 2→1 (STATE_POWER_ON)")
                    tft_dirty = True
                elif "1 switch 2." in line or "4 switch 2." in line:
                    self.power_on = False
                    self.head_locked = True
                    self.gear_parking = True
                    self.raw_speed_kmh = 0.0
                    self.power_w = 0
                    self._record_ev("rtos:fsm", "power_off", "ACM32F403 main_task 原生切换: STATE_POWER_OFF (熄屏)")
                    tft_dirty = True

        # Sync live PWM indicator mirrors (low/high beam) from ARM pwm_set_duty!
        lp = self.dis_emu.live_pwm
        cfg = self._live_rtos_cfg()
        if cfg is not None:
            self.low_beam = lp.get(cfg["pwm"]["low_beam"], 0) > 0
            self.high_beam = lp.get(cfg["pwm"]["high_beam"], 0) > 0

        if tft_dirty:
            self._refresh_outputs()

    def _record_ev(self, button: str, action: str, detail: str) -> None:
        self.key_events.append({
            "time": time.strftime("%H:%M:%S"),
            "button": button,
            "action": action,
            "detail": detail,
        })
        self.key_events = self.key_events[-20:]

    def _bridge_tft_tx_to_dis(self, tx_frames: List[bytes]) -> None:
        """Forward real 23->01 UART frames emitted by TFT v19.4 to DIS TFT R4 and feed replies back to TFT!"""
        if not tx_frames or self.dis_ops is None or self.tft_emu is None:
            return
        for frame in tx_frames:
            if len(frame) < 7 or frame[0] != 0x5A or frame[1] != 0xA5:
                continue
            self._live_uart_recent.append(f"23->01 {frame.hex().upper()}")
            self._live_uart_recent = self._live_uart_recent[-16:]
            reply = self.dis_ops.send_ble_frame(frame)
            if reply and len(reply) >= 7:
                self._mirror_v14_config_to_live()
                self._live_uart_recent.append(f"01->23 {reply.hex().upper()}")
                self._live_uart_recent = self._live_uart_recent[-16:]
                plen, src, dst, cmd, idx = reply[2], reply[3], reply[4], reply[5], reply[6]
                pay = reply[7 : 7 + plen]
                self.tft_emu.inject_uart_msg(src, dst, cmd, idx, pay)

    def _apply_music_action(self, action: str, source: str = "UI") -> str:
        """Execute stock BES2600 AVRCP music remote action via real ARM 0x0C035194 handler."""
        arm_evs: List[str] = []
        if action == "play_pause":
            if self.tft_emu is not None:
                arm_evs = self.tft_emu.send_music_key(1)
            self.media_connected = True
            self.media_playing = not self.media_playing
            self.media_last_avrcp = "PLAY" if self.media_playing else "PAUSE"
            tag = f"[ARM 0x0C035194->AVRCP {','.join(arm_evs) or self.media_last_avrcp}]"
            return f"{tag} {source} -> {'播放' if self.media_playing else '暂停'}: {self.media_title} - {self.media_artist}"
        if action == "next":
            if self.tft_emu is not None:
                arm_evs = self.tft_emu.send_music_key(2)
            self.media_connected = True
            self.media_track_idx = (self.media_track_idx + 1) % len(MUSIC_PLAYLIST)
            self.media_title, self.media_artist = MUSIC_PLAYLIST[self.media_track_idx]
            self.media_playing = True
            self.media_last_avrcp = "NEXT"
            tag = f"[ARM 0x0C035194->AVRCP {','.join(arm_evs) or 'NEXT'}]"
            return f"{tag} {source} -> 下一曲: {self.media_title} - {self.media_artist}"
        if action == "prev":
            if self.tft_emu is not None:
                arm_evs = self.tft_emu.send_music_key(3)
            self.media_connected = True
            self.media_track_idx = (self.media_track_idx - 1) % len(MUSIC_PLAYLIST)
            self.media_title, self.media_artist = MUSIC_PLAYLIST[self.media_track_idx]
            self.media_playing = True
            self.media_last_avrcp = "PREV"
            tag = f"[ARM 0x0C035194->AVRCP {','.join(arm_evs) or 'PREV'}]"
            return f"{tag} {source} -> 上一曲: {self.media_title} - {self.media_artist}"
        if action == "vol_up":
            self.media_volume = min(100, self.media_volume + 10)
            self.media_last_avrcp = f"VOL+ ({self.media_volume}%)"
            return f"[AVRCP VOLUME UP] {source} -> 蓝牙音量 {self.media_volume}%"
        if action == "vol_down":
            self.media_volume = max(0, self.media_volume - 10)
            self.media_last_avrcp = f"VOL- ({self.media_volume}%)"
            return f"[AVRCP VOLUME DOWN] {source} -> 蓝牙音量 {self.media_volume}%"
        if action == "disconnect":
            self.media_connected = False
            self.media_playing = False
            self.media_last_avrcp = "DISCONNECTED"
            return f"[AVRCP] {source} -> 断开蓝牙音频连接"
        if action == "connect":
            self.media_connected = True
            self.media_last_avrcp = "CONNECTED"
            return f"[AVRCP] {source} -> 已连接蓝牙音频 ({self.media_title})"
        if action == "exit":
            if self.tft_emu is not None:
                self.tft_emu.send_music_key(6)
            self.tft_page = "power"
            self.media_last_avrcp = "EXIT"
            return f"[ARM 0x0C035194 key=6] {source} -> 退出音乐页返回功率面板"
        return f"[AVRCP] {source} -> 音乐状态已更新"

    def set_music(self, req: MusicReq) -> Dict[str, Any]:
        with self.lock:
            if req.connected is not None:
                self.media_connected = bool(req.connected)
                if not self.media_connected:
                    self.media_playing = False
            if req.volume is not None:
                self.media_volume = max(0, min(100, int(req.volume)))
            if req.title is not None:
                self.media_title = req.title.strip() or "未播放音乐"
                self.media_connected = True
            if req.artist is not None:
                self.media_artist = req.artist.strip()
            if req.open_page and req.action != "exit":
                self.tft_page = "music"
            if req.action:
                detail = self._apply_music_action(req.action, "音乐遥控")
                self._record_ev("AVRCP", req.action, detail)
            else:
                self._record_ev("AVRCP", "meta", f"更新曲目: {self.media_title} - {self.media_artist}")
            self._refresh_outputs()
            return self.snapshot()

    def _dispatch_tft_multifunction(self, gesture: str, menu_code: int) -> Tuple[bool, str]:
        """Deliver real Multifunction menu_code (1/2/3/6) to BES2600 ARM 0x0C1DE92C / 0x0C045E98 and honor ARM page/AVRCP results."""
        assert self.tft_emu is not None
        # Keep music/BLE/navi params fresh inside TFT emulator before ARM 0x0C040084 / 0x0C1E1A56 reads them
        self.tft_emu._ble_connected = bool(self.ble_connected)
        self.tft_emu._ext["bt_music"] = (
            2 if (self.media_connected and self.media_playing) else (1 if self.media_connected else 0)
        )
        self.tft_emu._ext["navi_status"] = int(self.ext_params.get("navi_status", 0))

        was_open = self.tft_emu.is_menu_open()
        was_mod = self.tft_emu.is_stealth_mod_active()
        prev_page = self.tft_page
        is_open, tx_frames = self.tft_emu.send_menu_key(menu_code)
        self._bridge_tft_tx_to_dis(tx_frames)
        req_page = self.tft_emu.consume_requested_page()
        avrcp_evs = self.tft_emu.consume_avrcp_events()
        now_mod = self.tft_emu.is_stealth_mod_active()

        need_refresh = False
        avrcp_desc: List[str] = []
        for ev in avrcp_evs:
            if ev == "PLAY_PAUSE":
                self.media_connected = True
                self.media_playing = not self.media_playing
                self.media_last_avrcp = "PLAY" if self.media_playing else "PAUSE"
                avrcp_desc.append(f"AVRCP {'播放' if self.media_playing else '暂停'}: {self.media_title}")
                need_refresh = True
            elif ev == "NEXT":
                self.media_connected = True
                self.media_track_idx = (self.media_track_idx + 1) % len(MUSIC_PLAYLIST)
                self.media_title, self.media_artist = MUSIC_PLAYLIST[self.media_track_idx]
                self.media_playing = True
                self.media_last_avrcp = "NEXT"
                avrcp_desc.append(f"AVRCP 下一曲: {self.media_title}")
                need_refresh = True
            elif ev == "PREV":
                self.media_connected = True
                self.media_track_idx = (self.media_track_idx - 1) % len(MUSIC_PLAYLIST)
                self.media_title, self.media_artist = MUSIC_PLAYLIST[self.media_track_idx]
                self.media_playing = True
                self.media_last_avrcp = "PREV"
                avrcp_desc.append(f"AVRCP 上一曲: {self.media_title}")
                need_refresh = True

        if req_page and req_page in TFT_VIEWS and req_page != self.tft_page:
            self.tft_page = req_page
            need_refresh = True

        self.tft_rev += 1
        g_cn = {1: "单击", 2: "双击", 3: "三击", 6: "长按"}.get(menu_code, gesture)
        if was_mod is not None and now_mod is not None and now_mod != was_mod:
            mode_txt = "Mod 模式已开启 (真实车速/功率/v19.4菜单)" if now_mod else "已切回隐身模式 (原厂布局/0.4kW/25码)"
            return (True, f"[StealthMod ARM] 首页多功能键{g_cn} -> {mode_txt}")
        if req_page and req_page != prev_page:
            p_cn = {"music": "音乐控制页", "nav": "导航页", "power": "功率首页"}.get(req_page, req_page)
            return (True, f"[BES2600 ARM 0x00240901] 多功能键{g_cn} -> 切换至{p_cn}")
        if avrcp_desc:
            return (True, f"[BES2600 ARM 0x0C035194] 多功能键{g_cn} -> {', '.join(avrcp_desc)}")
        if is_open or was_open:
            state_cn = "已进入/停留在菜单" if is_open else "已退出菜单"
            return (False, f"[TFT v19.4 原生菜单] 多功能键{g_cn} -> {state_cn}")
        if menu_code == 6 and prev_page == "power" and not self.media_connected and not self.ext_params.get("navi_status", 0):
            return (False, "[BES2600 原厂 0x0C040084] 首页长按无响应 (蓝牙音乐未连接且未导航)")
        return (need_refresh, f"[BES2600 ARM key={menu_code}] 多功能键{g_cn} -> {self.tft_page}")

    def _apply_multifunction_from_uart(self, gesture: str, menu_code: int) -> None:
        # On BES2600 v341 / 0155 (Stock, v19.4, StealthMod), forward REAL menu_code (1/2/3/6) straight to ARM!
        if self.tft_emu is not None and not self.tft_emu._is_v342() and (
            self.tft_page in ("power", "music", "nav") or self.tft_emu.is_menu_open()
        ):
            _, detail = self._dispatch_tft_multifunction(gesture, menu_code)
            self._record_ev(f"GPIO F2 → ARM menu={menu_code}", gesture, detail)
            return

        nav_pages = ["power", "music", "nav", "pin", "qr", "alert", "seat"]
        if gesture == "click":
            if self.tft_page == "call":
                self.incoming_call = False
                detail = f"[ARM UART 0x61 menu={menu_code}] 多功能键单击 -> 接听蓝牙来电"
            elif self.tft_page == "music":
                detail = self._apply_music_action("play_pause", f"多功能键单击(menu={menu_code})")
            else:
                idx = (nav_pages.index(self.tft_page) + 1) % len(nav_pages) if self.tft_page in nav_pages else 0
                self.tft_page = nav_pages[idx]
                if self.tft_page == "pin":
                    self._reset_pin_entry(1)
                detail = f"[ARM UART 0x61 menu={menu_code}] 多功能键单击 -> 翻页至 {self.tft_page}"
        elif gesture == "double":
            self.tft_page = "music"
            detail = self._apply_music_action("next", f"多功能键双击(menu={menu_code})")
        elif gesture == "triple":
            if self.tft_page == "music":
                detail = self._apply_music_action("prev", f"多功能键三击(menu={menu_code})")
            else:
                self.tft_page = "nav"
                detail = f"[ARM UART 0x61 menu={menu_code}] 多功能键三击 -> 快捷切导航页"
        else:
            if self.tft_page == "call":
                self.incoming_call = False
                self.tft_page = "power"
                detail = f"[ARM UART 0x61 menu={menu_code}] 多功能键长按 -> 挂断来电返回功率面板"
            elif self.tft_page == "music":
                detail = self._apply_music_action("exit", f"多功能键长按(menu={menu_code})")
            else:
                self.seat_open = False
                self.tft_page = "power"
                detail = f"[ARM UART 0x61 menu={menu_code}] 多功能键长按 -> 返回功率面板"
        self._record_ev(f"GPIO F2 → ARM menu={menu_code}", gesture, detail)

    def _apply_plus_minus_from_rtos(self, delta: int) -> None:
        sym = "+" if delta > 0 else "-"
        knum = 7 if delta > 0 else 8
        if self.tft_page == "pin":
            msg = self._pin_adjust_digit(delta)
            self._record_ev(f"GPIO key[{knum}]", sym, f"[ARM mid_key {knum}] {msg}")
        elif self.tft_page == "music":
            self.media_volume = max(0, min(100, self.media_volume + delta * 10))
            self._record_ev(f"GPIO key[{knum}]", sym, f"[ARM mid_key {knum}] 蓝牙音量 {self.media_volume}%")
        else:
            # Manual p.11 & p.14:
            # - In MODE 1 with speed <= 5 km/h (READY), pressing '-' enters A (助力推行, 5 km/h cap)
            # - Pressing '+' in A mode returns to MODE 1; +/- does NOT auto-exit P-gear!
            if delta < 0 and not self.gear_parking and self.ride_mode == 1 and not self.push_mode and self.raw_speed_kmh <= 5.0:
                if not self._safety_interlock_reason():
                    self.push_mode = True
                    self.cruise = False
                    self._record_ev(f"GPIO key[{knum}]", "-", "[ARM mid_key 8] 车速≤5km/h 减档 -> 进入 A 档 (助力推行，限速 5 km/h)")
                else:
                    self._record_ev(f"GPIO key[{knum}]", "-", f"[ARM mid_key 8] 无法进入 A 档：{self._safety_interlock_reason()}")
            elif delta > 0 and self.push_mode:
                self.push_mode = False
                self.ride_mode = 1
                self._record_ev(f"GPIO key[{knum}]", "+", "[ARM mid_key 7] 退出 A 档 (助力推行) -> 回到 MODE 1")
            else:
                self.push_mode = False
                self.ride_mode = max(1, min(3, self.ride_mode + delta))
                p_hint = " (当前仍在P档，按开机键解除P档)" if self.gear_parking else ""
                self._record_ev(f"GPIO key[{knum}]", sym, f"[ARM mid_key {knum}] 切换至 MODE {self.ride_mode}{p_hint}")

    def _on_rtos_power_gesture(self, gesture: str) -> None:
        if self.dis_emu is None:
            return
        cfg = self._live_rtos_cfg()
        if not self.power_on:
            if cfg is not None:
                self.dis_emu.uc.mem_write(cfg["unlock_va"], b"\x01")
            self.power_on = True
            self.head_locked = False
            self.gear_parking = True
            self._reset_stealth_on_power_on()
            self._record_ev("GPIO D2 → ARM", gesture, "开机键触发 ACM32F403 原生 2→1 开机")
        elif self.tft_page == "pin":
            if gesture == "long":
                self.tft_page = "power"
                self._reset_pin_entry(1)
                self._record_ev("GPIO D2 → ARM", "long", "开机键长按 -> 退出密码锁")
            else:
                msg = self._pin_confirm_or_advance()
                self._record_ev("GPIO D2 → ARM", "click", f"开机键单击 -> {msg}")
        elif gesture == "long":
            if cfg is not None:
                self.dis_emu.uc.mem_write(cfg["lock_va"], b"\x01")
            self.power_on = False
            self.head_locked = True
            self.gear_parking = True
            self.cruise = False
            self.raw_speed_kmh = 0.0
            self.power_w = 0
            self._record_ev("GPIO D2 → ARM", "long", "开机键长按 -> 触发 ACM32F403 原生 1→2 关机熄屏")
        elif gesture == "double" or self.brake_active:
            self.seat_open = not self.seat_open
            self.tft_page = "seat" if self.seat_open else "power"
            how = "捏刹把+开机键" if self.brake_active else "开机键双击"
            self._record_ev("GPIO D2 → ARM", gesture, f"{how} -> {'座桶已弹开' if self.seat_open else '座桶已关闭'}")
        else:
            self.push_mode = False
            if self.gear_parking:
                interlock = self._safety_interlock_reason()
                if interlock:
                    self._record_ev("GPIO D2 → ARM", "click", f"无法进入 READY：{interlock}")
                else:
                    self.gear_parking = False
                    self._record_ev("GPIO D2 → ARM", "click", f"进入 READY 行驶 (MODE {self.ride_mode})")
            else:
                self.gear_parking = True
                self.cruise = False
                self._record_ev("GPIO D2 → ARM", "click", "切入 P档驻车")
        self._refresh_outputs()

    def _flush_non_rtos_mf_clicks(self) -> None:
        with self.lock:
            cnt = self._non_rtos_mf_clicks
            self._non_rtos_mf_clicks = 0
            self._non_rtos_mf_timer = None
        if cnt <= 0:
            return
        gesture = {1: "click", 2: "double", 3: "triple"}.get(cnt, "triple")
        self.handle_physical_key("multifunction", gesture)

    def handle_gpio_key(self, key: str, pressed: bool) -> Dict[str, Any]:
        """Directly drive an ACM32F403 hardware GPIO input pin HIGH/LOW for the live FreeRTOS firmware."""
        with self.lock:
            if not self.rtos_live or self.dis_emu is None:
                # Non-RTOS fallback (e.g. FZ1_60 / F2Z110MAX) -> full gesture timing -> handle_physical_key
                now = time.monotonic()
                if key == "auto_lamp":
                    if pressed:
                        self.auto_headlight = not self.auto_headlight
                        self._record_ev("AUTO LAMP", "auto_lamp", f"自动灯光{'开启' if self.auto_headlight else '关闭'}")
                        self._refresh_outputs()
                    return {"state": self.snapshot()}
                if pressed and key in ("turn_left", "turn_right", "turn_center", "hazard", "beam"):
                    return self.handle_physical_key(key, "click")
                if key in ("pass", "horn", "brake"):
                    return self.handle_physical_key(key, "down" if pressed else "up")
                if key == "multifunction":
                    if pressed:
                        self._non_rtos_down_at[key] = now
                        return {"state": self.snapshot()}
                    t0 = self._non_rtos_down_at.pop(key, None)
                    if t0 is None:
                        return {"state": self.snapshot()}
                    dur_ms = (now - t0) * 1000.0
                    if self._non_rtos_mf_timer is not None:
                        self._non_rtos_mf_timer.cancel()
                        self._non_rtos_mf_timer = None
                    if dur_ms >= 750.0:
                        self._non_rtos_mf_clicks = 0
                        return self.handle_physical_key("multifunction", "long")
                    self._non_rtos_mf_clicks = min(3, self._non_rtos_mf_clicks + 1)
                    if self._non_rtos_mf_clicks >= 3:
                        self._non_rtos_mf_clicks = 0
                        return self.handle_physical_key("multifunction", "triple")
                    t = threading.Timer(0.32, self._flush_non_rtos_mf_clicks)
                    t.daemon = True
                    self._non_rtos_mf_timer = t
                    t.start()
                    return {"state": self.snapshot()}
                if key == "power":
                    if pressed:
                        self._non_rtos_down_at[key] = now
                        return {"state": self.snapshot()}
                    t0 = self._non_rtos_down_at.pop(key, None)
                    if t0 is None:
                        return {"state": self.snapshot()}
                    dur_ms = (now - t0) * 1000.0
                    if dur_ms >= 900.0:
                        self._non_rtos_pwr_last_up = 0.0
                        return self.handle_physical_key("power", "long")
                    if (now - self._non_rtos_pwr_last_up) <= 0.35 and self.tft_page != "pin":
                        self._non_rtos_pwr_last_up = 0.0
                        return self.handle_physical_key("power", "double")
                    self._non_rtos_pwr_last_up = now
                    return self.handle_physical_key("power", "click")
                if key in ("plus", "minus"):
                    if pressed:
                        self._non_rtos_down_at[key] = now
                        return {"state": self.snapshot()}
                    t0 = self._non_rtos_down_at.pop(key, None)
                    if t0 is None:
                        return {"state": self.snapshot()}
                    gesture = "long" if ((now - t0) * 1000.0) >= 600.0 else "click"
                    return self.handle_physical_key(key, gesture)
                if key == "custom":
                    if pressed:
                        self._non_rtos_down_at[key] = now
                        return {"state": self.snapshot()}
                    t0 = self._non_rtos_down_at.pop(key, None)
                    if t0 is None:
                        return {"state": self.snapshot()}
                    gesture = "long" if ((now - t0) * 1000.0) >= 600.0 else "click"
                    return self.handle_physical_key("custom", gesture)
                return {"state": self.snapshot()}

            if key == "auto_lamp":
                if pressed:
                    self.auto_headlight = not self.auto_headlight
                    # Real GPIOD[5] (0x0305) auto_lamp switch pin (active-LOW when ON)
                    self.dis_emu.set_gpio_pin(0x0305, 0 if self.auto_headlight else 1)
                    if self.auto_headlight:
                        self.dis_emu.set_gpio_pin(0x030A, 1)
                        self.dis_emu.set_gpio_pin(0x0400, 1)
                    self._record_ev("GPIO D5", "auto_lamp", f"拉{'低' if self.auto_headlight else '高'} GPIOD[5] -> 自动灯光{'开启' if self.auto_headlight else '关闭'}")
                return {"state": self.snapshot()}

            if key == "beam":
                if pressed:
                    # Toggle Low Beam via REAL GPIOD[10] (0x030A) pin (turning off auto_lamp latch)
                    if not self.low_beam:
                        self.auto_headlight = False
                        self.dis_emu.set_gpio_pin(0x0305, 1)
                        self.dis_emu.set_gpio_pin(0x030A, 0)
                        self.dis_emu.set_gpio_pin(0x0400, 1)
                        self._record_ev("GPIO D10", "low_beam", "拉低 GPIOD[10] -> ARM 固件开启近光灯")
                    else:
                        self.dis_emu.set_gpio_pin(0x030A, 1)
                        self.dis_emu.set_gpio_pin(0x0400, 1)
                        self._record_ev("GPIO D10", "off", "释放 GPIOD[10] -> ARM 固件关闭近光灯")
                return {"state": self.snapshot()}

            if key in ("horn", "brake"):
                return self.handle_physical_key(key, "down" if pressed else "up")

            if key == "custom":
                now_ms = self.dis_emu.sim_time_ms
                if pressed:
                    self._custom_hold_start_ms = now_ms
                    self._custom_long_fired = False
                    self._record_ev("ECU CRUISE ↓", "down", "按下巡航/倒车键 -> 送入虚拟控制器")
                else:
                    if self._custom_long_fired:
                        self.handle_physical_key("custom", "up")
                    elif self._custom_hold_start_ms is not None:
                        self.handle_physical_key("custom", "click")
                    self._custom_hold_start_ms = None
                    self._custom_long_fired = False
                return {"state": self.snapshot()}

            pin_id = MZMIX2024_GPIO_KEYS.get(key)
            if pin_id is not None:
                now_ms = self.dis_emu.sim_time_ms
                # Direct 1:1 hardware GPIO input level (ZERO software debounce/hold delay):
                # pressed=True -> pin LOW (0), pressed=False -> pin HIGH (1)
                self.dis_emu.set_gpio_pin(pin_id, 0 if pressed else 1)

                if key == "power":
                    if pressed:
                        self._power_hold_start_ms = now_ms
                        self._power_long_fired = False
                    else:
                        if self._power_hold_start_ms is not None and not self._power_long_fired:
                            if (now_ms - self._power_last_release_ms) <= 350 and self.tft_page != "pin":
                                self._on_rtos_power_gesture("double")
                                self._power_last_release_ms = -10000
                            else:
                                self._on_rtos_power_gesture("click")
                                self._power_last_release_ms = now_ms
                        self._power_hold_start_ms = None
                elif key == "multifunction" and pressed:
                    self._record_ev("GPIO F2 ↓", "down", "拉低 GPIOF[2] -> 直通 ACM32F403 固件")
                elif key in ("plus", "minus") and pressed:
                    pname = "GPIOD[3] (+)" if key == "plus" else "GPIOD[12] (-)"
                    self._record_ev(f"GPIO {pname} ↓", "down", f"拉低 {pname} -> 直通 ACM32F403 固件")
                elif key in ("turn_left", "turn_right", "turn_center", "hazard") and pressed:
                    self._record_ev(f"GPIO {pin_id:#06x} ↓", "down", f"拉低 {key} 硬件引脚 -> 直通 ACM32F403 固件")
            return {"state": self.snapshot()}

    def load_dis(self, name: str, boot: bool = False, boot_ms: int = 2500) -> Dict[str, Any]:
        was_live = self.rtos_live
        self.stop_live_rtos()
        with self.lock:
            path = self._resolve_path(name)
            fw = load_firmware(path)
            if fw.kind != "DIS":
                raise ValueError(f"{name} is a {fw.kind} firmware, expected DIS")
            self.dis_emu = DisEmulator(fw)
            self.dis_eval_emu = DisEmulator(fw)
            self.dis_ops = DisOperations(self.dis_eval_emu)
            self.dis_booted = False
            self.ble_history.clear()
            if boot:
                self.dis_emu.step_ms(boot_ms)
                self.dis_booted = True
            self._refresh_outputs()
        if was_live and self._live_rtos_cfg() is not None:
            return self.start_live_rtos()
        return self.snapshot()

    def boot_dis(self, boot_ms: int = 2500) -> Dict[str, Any]:
        with self.lock:
            if self.dis_emu is None:
                raise ValueError("No DIS firmware loaded")
            self.dis_emu.step_ms(boot_ms)
            self.dis_booted = True
            self._refresh_outputs()
            return self.snapshot()

    def load_tft(self, name: str) -> Dict[str, Any]:
        with self.lock:
            path = self._resolve_path(name)
            fw = load_firmware(path)
            if fw.kind != "TFT":
                raise ValueError(f"{name} is a {fw.kind} firmware, expected TFT")
            self.tft_emu = TftEmulator(fw)
            self._refresh_outputs()
            return self.snapshot()

    def _safety_interlock_reason(self) -> Optional[str]:
        """Return reason string if hardware sensors interlock the scooter in P-gear."""
        if self.kickstand_down:
            return "边撑未收起 (SIDE传感器拦截，强制P档)"
        if self.charger_state != "unplugged":
            return "充电器已插入 (充电保护，强制P档)"
        if self.head_locked:
            return "龙头电子锁已上锁 (强制P档)"
        if self.imu_state == "fall":
            return "六轴IMU检测到车辆侧倾倒车 (紧急断电P档)"
        if self.seat_interlock_enabled and not self.seat_occupied:
            return "坐垫感应器未检测到落座 (坐垫驻车联动 驻车保护)"
        return None

    def _sample_hw_indicators(self, t_ms: int) -> Dict[str, Any]:
        """Run ACM32F403's REAL ARM disp_task_run (0x1DBE0) + LED/RGB PWM drivers."""
        if self.dis_ops is None:
            return {"rgb": [0, 0, 0], "rgb_leds": [[0, 0, 0]] * 4, "pwm": {}, "tick_ms": t_ms}
        self.dis_ops.gear_parking = self.gear_parking
        self.dis_ops.power_raw = self.power_w
        hazard_on = self.hazard or self.imu_state in ("fall", "shock")
        left_mode = 2 if (hazard_on or self.turn_signal == "left") else 0
        right_mode = 2 if (hazard_on or self.turn_signal == "right") else 0
        # Manual p.11: Low battery LED lights up on last bar (<=10%, ~43.3V); ABS warning lights when speed >= 5 km/h
        low_power_on = self.voltage_v is not None and self.voltage_v <= 43.3
        abs_warn = (not self.abs_enabled or self.fault_active) and self.raw_speed_kmh >= 5.0
        charge_mode = 1 if self.charger_state == "full" else (2 if self.charger_state in ("charging", "trickle") else 0)
        # Ambient Light Sensor (0..1000 lux) -> real DIS backlight PWM duty (90..255)
        backlight_duty = int(round(90 + (max(0, min(1000, self.ambient_lux)) / 1000.0) * 165))
        res = self.dis_ops.render_indicators_and_rgb(
            tick_ms=t_ms,
            power_on=self.power_on,
            left_turn_mode=left_mode,
            right_turn_mode=right_mode,
            abs_mode=1 if abs_warn else 0,
            low_power_mode=2 if low_power_on else 0,
            obd_mode=1 if (self.fault_active or self.imu_state == "fall") else 0,
            ready_mode=1 if (self.power_on and not self.gear_parking) else 0,
            low_beam_mode=1 if self.low_beam else 0,
            high_beam_mode=1 if (self.high_beam or self.pass_beam) else 0,
            backlight_duty=backlight_duty,
            charge_mode=charge_mode,
            ble_mode=1 if self.ble_connected else 0,
        )
        self.last_hw_pwm = dict(res.get("pwm", {}))
        return res

    def _refresh_outputs(self) -> None:
        if self.dis_ops is not None:
            self.dis_ops.gear_parking = self.gear_parking
            self.dis_ops.voltage_v = self.voltage_v or 0.0
            self.dis_ops.power_raw = self.power_w
            if self.rtos_live and self.dis_emu is not None:
                self._sync_rtos_sensors()
                self.last_speed_eval = self.dis_ops.eval_display_speed(
                    self.raw_speed_kmh, push_mode=self.push_mode
                )
                # In live RTOS mode, SegLCD RAM comes 100% directly from live FreeRTOS 0x2000CDF4!
                self.last_seglcd = self._read_live_seglcd()
            else:
                self.last_speed_eval = self.dis_ops.eval_display_speed(
                    self.raw_speed_kmh, push_mode=self.push_mode
                )
                disp_spd = float(self.last_speed_eval.get("display_kmh", self.raw_speed_kmh))
                soc_pct = (
                    int(max(0, min(100, round((self.voltage_v - 42.0) / (54.6 - 42.0) * 100))))
                    if self.voltage_v is not None else 0
                )
                now_tm = time.localtime()
                hhmm = now_tm.tm_hour * 100 + now_tm.tm_min
                # Exact hardware SegLCD icon bits 0..4 from DIS table @ 0x5A52C..0x5A5BC:
                # 0=cruise, 1=high_temp, 2=low_temp, 3=malfunction, 4=recycle(EABS regen)
                self.last_seglcd = self.dis_ops.render_seglcd(
                    display_kmh=disp_spd,
                    gear_parking=self.gear_parking,
                    ride_mode=self.ride_mode,
                    soc_pct=soc_pct,
                    hhmm=hhmm,
                    odo_km=int(self.odo_km),
                    power_on=self.power_on,
                    icon_bits={
                        0: 1 if self.cruise else 0,
                        1: 1 if self.battery_temp_c > 40 else 0,
                        2: 1 if self.battery_temp_c < 5 else 0,
                        3: 1 if (self.fault_active or self.imu_state == "fall") else 0,
                        4: 1 if ((self.brake_active and disp_spd > 2.0) or self.power_w < -20) else 0,
                    },
                )
                t_ms = int((time.monotonic() - self._start_wall) * 1000)
                self._sample_hw_indicators(t_ms)
        if self.tft_emu is not None:
            now_tm = time.localtime()
            self.tft_emu.update(
                voltage_v=self.voltage_v,
                power_w=self.power_w,
                inject_uart_voltage=self.inject_uart_voltage,
                page=self.tft_page,
                tcs_enabled=self.tcs_enabled,
                abs_enabled=self.abs_enabled,
                ble_connected=self.ble_connected,
                temp_c=self.battery_temp_c,
                charging_trickle=(self.charger_state == "trickle"),
                clock_hm=(now_tm.tm_hour, now_tm.tm_min),
                pin_state={
                    "mode": self.pin_mode,
                    "cursor": self.pin_cursor,
                    "status": self.pin_status,
                    "error_num": self.pin_error_num,
                    "seconds": self.pin_seconds,
                    "digits": self.pin_digits,
                },
                tpms_enabled=self.tpms_enabled,
                tpms_front_bar=self.tpms_front_bar,
                tpms_rear_bar=self.tpms_rear_bar,
                tpms_alert=self.tpms_alert,
                gsm_signal=self.gsm_signal,
                gps_signal=self.gps_signal,
                weather_enabled=self.weather_enabled,
                weather_type=self.weather_type,
                weather_temp_c=self.weather_temp_c,
                nos_status=self.nos_status,
                nos_pct=int(round(self.nos_pct)),
                ext_params={
                    **self.ext_params,
                    "back_up_mode": 1 if self.reverse_mode else 0,
                    "push_forward_mode": 1 if self.push_mode else 0,
                    "brake_on": 1 if self.brake_active else 0,
                    "driver_parking": 1 if self.gear_parking else 0,
                    "current_speed": int(round(self.raw_speed_kmh * 10)),
                    "charging_status": 1 if self.charger_state in ("charging", "trickle") else 0,
                    "charge_full": 1 if self.charger_state == "full" else 0,
                    "high_temp_warn": 1 if self.battery_temp_c > 40 else 0,
                    "low_temp_warn": 1 if self.battery_temp_c < 5 else 0,
                    "bt_music": 2 if (self.media_connected and self.media_playing) else (1 if self.media_connected else 0),
                    "incoming_call": 1 if self.incoming_call else 0,
                    "position_beam": 1 if (self.low_beam or self.high_beam) else 0,
                },
                music_title=self.media_title if self.media_connected else "未播放音乐",
                music_artist=self.media_artist if self.media_connected else "",
            )
            self.tft_rev += 1

    def set_telemetry(self, req: TelemetryReq) -> Dict[str, Any]:
        with self.lock:
            interlock = self._safety_interlock_reason()
            if interlock is not None:
                self.gear_parking = True
                self.push_mode = False
                self.raw_speed_kmh = 0.0
                self.power_w = 0
            else:
                self.raw_speed_kmh = req.raw_speed_kmh
                self.push_mode = req.push_mode
                self.gear_parking = req.gear_parking
                self.power_w = req.power_w
            self.ride_mode = max(1, min(3, req.ride_mode))
            self.voltage_v = req.voltage_v
            self.inject_uart_voltage = req.inject_uart_voltage
            if req.tft_page in TFT_VIEWS:
                self.tft_page = req.tft_page
            self._refresh_outputs()
            return self.snapshot()

    def set_sensors(self, req: SensorReq) -> Dict[str, Any]:
        """Update original scooter hardware sensors (kickstand, seat, NFC, headlock, charger, ALS, IMU, temp, fault, BLE)."""
        with self.lock:
            events: List[str] = []
            if req.kickstand_down is not None:
                self.kickstand_down = bool(req.kickstand_down)
                if self.kickstand_down:
                    self.gear_parking = True
                    self.push_mode = False
                    self.reverse_mode = False
                    self.cruise = False
                    self.raw_speed_kmh = 0.0
                    self.power_w = 0
                    events.append("边撑放下 (SIDE传感器触发 -> 强制切入P档断电)")
                else:
                    # Manual p.19: 本车具有驻车感应，在边撑收起后，即可骑行
                    if self.power_on and self._safety_interlock_reason() is None:
                        self.gear_parking = False
                        events.append("边撑收起 (驻车感应解除 -> 自动进入 READY 可骑行)")
                    else:
                        events.append("边撑收起 (SIDE传感器解除)")
            if req.seat_occupied is not None:
                self.seat_occupied = bool(req.seat_occupied)
                if self.seat_interlock_enabled and not self.seat_occupied and self.raw_speed_kmh <= 2:
                    self.gear_parking = True
                    self.cruise = False
                    self.raw_speed_kmh = 0.0
                    self.power_w = 0
                    events.append("坐垫离座 (seat_ad_raw_val -> 坐垫驻车联动 自动P档)")
                else:
                    events.append("坐垫感应: 骑行者已落座" if self.seat_occupied else "坐垫感应: 离座")
            if req.seat_interlock_enabled is not None:
                self.seat_interlock_enabled = bool(req.seat_interlock_enabled)
                events.append(f"坐垫驻车联动 坐垫联动 {'开启' if self.seat_interlock_enabled else '关闭'}")
            if req.head_locked is not None:
                self.head_locked = bool(req.head_locked)
                if self.head_locked:
                    self.gear_parking = True
                    self.cruise = False
                    self.raw_speed_kmh = 0.0
                    self.power_w = 0
                    events.append("龙头电子锁已上锁 (mid_head_lock_close -> 强制P档)")
                else:
                    events.append("龙头电子锁已解锁 (mid_head_lock_open)")
            if req.charger_state is not None and req.charger_state in ("unplugged", "charging", "trickle", "full"):
                self.charger_state = req.charger_state
                if self.charger_state != "unplugged":
                    self.power_on = True
                    self.gear_parking = True
                    self.push_mode = False
                    self.cruise = False
                    self.raw_speed_kmh = 0.0
                    self.power_w = 0
                    if self.charger_state == "full":
                        self.voltage_v = 54.6
                        self.tft_page = "charge_done"
                        events.append("充电器: 充电已完成 (TFT切换至原生「充电已完成」页)")
                    elif self.charger_state == "trickle":
                        self.voltage_v = max(self.voltage_v or 52.8, 53.8)
                        self.tft_page = "charging"
                        events.append("充电器: 涓流养护中 (TFT切换至原生「涓流养护」页)")
                    else:
                        self.tft_page = "charging"
                        events.append("充电器已插入 (bfg_bool_charger_in -> 强制P档 + TFT充电页 + 充电灯闪烁)")
                else:
                    if self.tft_page in ("charging", "charge_done"):
                        self.tft_page = "power"
                    events.append("充电器已拔出 (恢复功率面板)")
            if req.ambient_lux is not None:
                self.ambient_lux = max(0, min(1000, int(req.ambient_lux)))
                if self.auto_headlight:
                    if self.ambient_lux < 250 and not self.low_beam:
                        self.low_beam = True
                        events.append(f"环境光 {self.ambient_lux} lux (暗) -> 自动开启近光灯 + 调节背光PWM")
                    elif self.ambient_lux >= 350 and self.low_beam and not self.high_beam:
                        self.low_beam = False
                        events.append(f"环境光 {self.ambient_lux} lux (亮) -> 自动关闭近光灯 + 提高背光PWM")
                    else:
                        events.append(f"环境光传感器 visble_ad = {self.ambient_lux} lux (实时调整断码屏背光PWM)")
                else:
                    events.append(f"环境光传感器 visble_ad = {self.ambient_lux} lux")
            if req.auto_headlight is not None:
                self.auto_headlight = bool(req.auto_headlight)
                if self.auto_headlight:
                    self.low_beam = self.ambient_lux < 250 or self.high_beam
                events.append(f"自动大灯 (ALS) {'开启' if self.auto_headlight else '关闭'}")
            if req.imu_state is not None and req.imu_state in ("upright", "fall", "shock"):
                self.imu_state = req.imu_state
                if self.imu_state == "fall":
                    self.gear_parking = True
                    self.cruise = False
                    self.raw_speed_kmh = 0.0
                    self.power_w = 0
                    events.append("六轴IMU (LSM6DSX/QMI8658A): 检测到倾倒 (>45°) -> 断电P档 + 双闪 + 故障灯")
                elif self.imu_state == "shock":
                    events.append("六轴IMU: 检测到驻车震动报警 (ecu_inf_shock_alarm -> 双闪警示)")
                else:
                    events.append("六轴IMU: 车身恢复直立正常状态")
            if req.battery_temp_c is not None:
                self.battery_temp_c = max(-20, min(75, int(req.battery_temp_c)))
                if self.battery_temp_c > 40:
                    events.append(f"电池温度 {self.battery_temp_c}°C (>40°C) -> 触发 DIS 真实高温报警图标 (bit 3)")
                elif self.battery_temp_c < 5:
                    events.append(f"电池温度 {self.battery_temp_c}°C (<5°C) -> 触发 DIS 真实低温报警图标 (bit 83)")
                else:
                    events.append(f"电池温度传感器 = {self.battery_temp_c}°C (正常 5~40°C)")
            if req.fault_active is not None:
                self.fault_active = bool(req.fault_active)
                if self.fault_active:
                    self.tft_page = "alert"
                    events.append("故障注入: DIS 真实故障扳手断码(bit 3) + OBD灯 + TFT原生故障页")
                else:
                    if self.tft_page == "alert":
                        self.tft_page = "power"
                    events.append("故障状态已清除")
            if req.ble_connected is not None:
                self.ble_connected = bool(req.ble_connected)
                events.append(f"蓝牙 BLE {'已连接 (GPIO 0x40A=1)' if self.ble_connected else '已断开 (GPIO 0x40A=0)'}")
            if req.tcs_enabled is not None:
                self.tcs_enabled = bool(req.tcs_enabled)
                events.append(f"TCS 牵引力控制 -> {'ON' if self.tcs_enabled else 'OFF'}")
            if req.abs_enabled is not None:
                self.abs_enabled = bool(req.abs_enabled)
                events.append(f"ABS 防抱死 -> {'ON' if self.abs_enabled else 'OFF'}")
            if req.tpms_enabled is not None:
                self.tpms_enabled = bool(req.tpms_enabled)
                events.append(f"蓝牙胎压传感器 (TPMS) -> {'已连接' if self.tpms_enabled else '已关闭'}")
            if req.tpms_front_bar is not None:
                self.tpms_front_bar = round(max(0.5, min(4.0, float(req.tpms_front_bar))), 1)
                events.append(f"前轮胎压 = {self.tpms_front_bar:.1f} bar")
            if req.tpms_rear_bar is not None:
                self.tpms_rear_bar = round(max(0.5, min(4.0, float(req.tpms_rear_bar))), 1)
                events.append(f"后轮胎压 = {self.tpms_rear_bar:.1f} bar")
            if req.tpms_alert is not None:
                self.tpms_alert = bool(req.tpms_alert)
                events.append(f"胎压异常报警 -> {'触发' if self.tpms_alert else '正常'}")
            if req.gsm_signal is not None:
                self.gsm_signal = max(0, min(4, int(req.gsm_signal)))
                events.append(f"4G/GSM 信号 -> {self.gsm_signal} 格" if self.gsm_signal else "4G/GSM 信号 -> 无信号")
            if req.gps_signal is not None:
                self.gps_signal = max(0, min(2, int(req.gps_signal)))
                g_txt = {0: "无信号", 1: "弱", 2: "强"}[self.gps_signal]
                events.append(f"GPS 卫星信号 -> {g_txt}")
            if req.weather_enabled is not None:
                self.weather_enabled = bool(req.weather_enabled)
                events.append(f"天气显示 -> {'开启' if self.weather_enabled else '隐藏'}")
            if req.weather_type is not None:
                self.weather_type = max(0, min(6, int(req.weather_type)))
                w_txt = {0: "隐藏", 1: "晴", 2: "多云", 3: "阴", 4: "雨", 5: "雷阵雨", 6: "雪"}.get(self.weather_type, str(self.weather_type))
                events.append(f"天气类型 -> {w_txt}")
            if req.weather_temp_c is not None:
                self.weather_temp_c = max(-20, min(50, int(req.weather_temp_c)))
                events.append(f"室外天气温度 -> {self.weather_temp_c}°C")
            if req.nos_status is not None:
                self.nos_status = max(0, min(3, int(req.nos_status)))
                if self.nos_status == 3 and self.nos_pct <= 0:
                    self.nos_pct = 100.0
                n_txt = {0: "隐藏", 1: "DISABLED (禁用)", 2: "READY (就绪)", 3: "🔥 BOOSTING (氮气加速中)"}[self.nos_status]
                events.append(f"氮气加速 (NOS) -> {n_txt}")
            if req.nos_pct is not None:
                self.nos_pct = float(max(0, min(100, int(req.nos_pct))))
                events.append(f"氮气余量 -> {int(self.nos_pct)}%")
            if req.ext_params:
                changed = []
                for k, v in req.ext_params.items():
                    if k in self.ext_params:
                        self.ext_params[k] = int(v)
                        changed.append(f"{k}={int(v)}")
                if changed:
                    events.append("扩展总线参数 -> " + ", ".join(changed))
            if req.action == "nfc_power":
                cfg = self._live_rtos_cfg()
                self.power_on = not self.power_on
                if self.power_on:
                    self.head_locked = False
                    self.gear_parking = True
                    if self.rtos_live and self.dis_emu is not None and cfg is not None:
                        self.dis_emu.uc.mem_write(cfg["unlock_va"], b"\x01")
                    self._reset_stealth_on_power_on()
                    events.append("[NFC FM17622] 刷卡鉴权成功 -> 解锁龙头锁并开机 (P档)")
                else:
                    self.head_locked = True
                    self.gear_parking = True
                    self.raw_speed_kmh = 0.0
                    self.power_w = 0
                    if self.rtos_live and self.dis_emu is not None and cfg is not None:
                        self.dis_emu.uc.mem_write(cfg["lock_va"], b"\x01")
                    events.append("[NFC FM17622] 刷卡锁车 -> 熄屏关机并自动上龙头锁")
            elif req.action == "nfc_seat":
                self.seat_open = not self.seat_open
                if self.power_on:
                    self.tft_page = "seat" if self.seat_open else "power"
                events.append("[NFC FM17622] 刷卡弹开座桶 (open bucket by nfc)" if self.seat_open else "座桶已关闭")
            elif req.action == "incoming_call":
                self.incoming_call = True
                if self.power_on:
                    self.tft_page = "call"
                events.append("[BLE HFP] 收到手机来电 -> 左屏切换至原生「来电接听」页")
            elif req.action == "hangup_call":
                self.incoming_call = False
                if self.tft_page == "call":
                    self.tft_page = "power"
                events.append("[BLE HFP] 来电已挂断")

            if events:
                ts = time.strftime("%H:%M:%S")
                self.key_events.append({"time": ts, "button": "sensor", "action": "update", "detail": " / ".join(events)})
                self.key_events = self.key_events[-20:]
            self._refresh_outputs()
            return self.snapshot()

    def get_seglcd_boot_anim(self) -> Dict[str, Any]:
        with self.lock:
            if self.dis_ops is None:
                return {"frames": []}
            frames = self.dis_ops.render_seglcd_boot_frames()
            # Re-restore live normal LCD RAM after sampling boot sweep
            self._refresh_outputs()
            return {
                "family": self.dis_ops.profile.family,
                "frame_count": len(frames),
                "frame_ms": 95,
                "frames": frames,
                "tft_note": "BES2600 左侧开机视频 (lv_mpeg2 @ 0x0C03392C) 存放在主板独立外置 SPI Flash 媒体分区，不包含在 TFT_APP.bin 升级包中；右侧断码屏为 ACM32F403 固件内置 mold[0] 真实 11 帧硬件扫屏动画。",
            }

    def _build_live_pwm_dict(self) -> Dict[str, int]:
        """Read 100% pure hardware indicator PWM/GPIO outputs directly from live running ACM32F403 FreeRTOS!"""
        assert self.dis_emu is not None
        lp = self.dis_emu.live_pwm
        cfg = self._live_rtos_cfg() or LIVE_RTOS_CFG["MZMIX2024"]
        pm = cfg["pwm"]
        # ZERO Python LED overlays: every single indicator reflects ONLY what the ARM firmware wrote to pwm_set_duty / gpio_write!
        raw_bl = lp.get(pm["backlight"], 100)
        bl_255 = min(255, int(round(raw_bl * 2.55))) if raw_bl <= 100 else min(255, raw_bl)
        return {
            "left_turn": lp.get(pm["left_turn"], 0),
            "right_turn": lp.get(pm["right_turn"], 0),
            "abs": lp.get(pm["abs"], 0),
            "low_power": lp.get(pm["low_power"], 0),
            "obd": lp.get(pm["obd"], 0),
            "ready": lp.get(pm["ready"], 0),
            "low_beam": lp.get(pm["low_beam"], 0),
            "high_beam": lp.get(pm["high_beam"], 0),
            "backlight": bl_255,
            "charge": lp.get(pm["charge"], 0),
            "ble": self.dis_emu.live_gpio_out.get(0x40A, 0),
        }

    def sample_rgb(self) -> Dict[str, Any]:
        """Real-time ARM hardware tick: reads 100% live FreeRTOS SegLCD RAM, RGB, PWM, GPIO, UART, and FSM state."""
        with self.lock:
            t_ms = int((time.monotonic() - self._start_wall) * 1000)
            if self.rtos_live and self.dis_emu is not None and self.dis_ops is not None:
                cfg = self._live_rtos_cfg() or LIVE_RTOS_CFG["MZMIX2024"]
                fsm = self.dis_emu.uc.mem_read(cfg["fsm_va"], 1)[0]
                live_seg = self._read_live_seglcd()
                self.last_seglcd = live_seg
                if not self.power_on or fsm in (2, 3):
                    rgb = [0, 0, 0]
                    pwm = {k: 0 for _, k in self.dis_ops._IND_DISP_IDS}
                else:
                    r, g, b = self.dis_emu.rgb_leds[0]
                    rgb = [r, g, b]
                    pwm = self._build_live_pwm_dict()
                recent_rtt = [
                    l for l in self.dis_emu.log_buffer[-40:]
                    if "imu_ops" not in l and "d0 = 0x0" not in l
                ][-18:]
                return {
                    "tick_ms": self.dis_emu.sim_time_ms,
                    "rtos_live": True,
                    "fsm_state": fsm,
                    "rgb": rgb,
                    "rgb_leds": [rgb] * 4,
                    "pwm": pwm,
                    "gear_parking": self.gear_parking,
                    "ride_mode": self.ride_mode,
                    "push_mode": self.push_mode,
                    "clamped": bool(self.last_speed_eval.get("clamped", False)),
                    "seglcd": live_seg,
                    "has_lighting_v14": self.dis_ops.profile.has_lighting_v14,
                    "power_on": self.power_on,
                    "tft_page": self.tft_page,
                    "tft_rev": self.tft_rev,
                    "key_event": self.key_events[-1] if self.key_events else None,
                    "rtt_tail": "\n".join(recent_rtt),
                    "uart_tx_recent": list(self._live_uart_recent[-6:]),
                    "insns": self.dis_emu.total_insns,
                    "systick": self.dis_emu.core.systick_count,
                    "pendsv": self.dis_emu.core.pendsv_count,
                }
            if not self.power_on or self.dis_ops is None:
                return {
                    "tick_ms": t_ms,
                    "rtos_live": False,
                    "rgb": [0, 0, 0],
                    "rgb_leds": [[0, 0, 0]] * 4,
                    "pwm": {k: 0 for _, k in self.dis_ops._IND_DISP_IDS} if self.dis_ops else {},
                    "has_lighting_v14": False,
                    "power_on": self.power_on,
                    "tft_page": self.tft_page,
                    "tft_rev": self.tft_rev,
                }
            res = self._sample_hw_indicators(t_ms)
            return {
                "tick_ms": t_ms,
                "rtos_live": False,
                "rgb": res["rgb"],
                "rgb_leds": res["rgb_leds"],
                "pwm": res["pwm"],
                "gear_parking": self.gear_parking,
                "ride_mode": self.ride_mode,
                "push_mode": self.push_mode,
                "clamped": bool(self.last_speed_eval.get("clamped", False)),
                "seglcd": self.last_seglcd,
                "has_lighting_v14": self.dis_ops.profile.has_lighting_v14,
                "power_on": self.power_on,
                "tft_page": self.tft_page,
                "tft_rev": self.tft_rev,
                "key_event": self.key_events[-1] if self.key_events else None,
                "uart_tx_recent": list(self._live_uart_recent[-6:]),
            }

    def handle_button(self, button: str, action: str = "press") -> Dict[str, Any]:
        """Handle a physical handlebar / scooter button press and drive real DIS/TFT state."""
        page_cycle = list(TFT_VIEWS.keys())
        tracks = ["Night Ride - Synth", "Electric Breeze", "City Synth", "City Cruise"]
        with self.lock:
            detail = ""
            need_refresh = True

            if button == "power_long":
                self.power_on = not self.power_on
                if self.power_on:
                    self.head_locked = False
                    self.gear_parking = True
                else:
                    self.head_locked = True
                    self.raw_speed_kmh = 0.0
                    self.power_w = 0
                detail = "整车通电开机 (解锁龙头锁, 进入P档)" if self.power_on else "整车长按关机 (熄屏并上龙头锁)"
            elif not self.power_on:
                detail = "当前处于关机状态，请先长按电源键或刷NFC卡开机"
                need_refresh = False
            elif button == "power_short":
                self.push_mode = False
                if self.gear_parking:
                    interlock = self._safety_interlock_reason()
                    if interlock:
                        detail = f"无法进入 READY：{interlock}"
                    else:
                        self.gear_parking = False
                        detail = f"进入 READY 行驶 (MODE {self.ride_mode})"
                else:
                    self.gear_parking = True
                    self.cruise = False
                    detail = "切换至 P档驻车"
            elif button == "turn_left":
                self.hazard = False
                self.turn_signal = "off" if self.turn_signal == "left" else "left"
                detail = "左转向灯开启" if self.turn_signal == "left" else "转向灯回中"
                need_refresh = False
            elif button == "turn_right":
                self.hazard = False
                self.turn_signal = "off" if self.turn_signal == "right" else "right"
                detail = "右转向灯开启" if self.turn_signal == "right" else "转向灯回中"
                need_refresh = False
            elif button == "turn_center":
                self.turn_signal = "off"
                self.hazard = False
                detail = "转向灯 / 双闪回中关闭"
                need_refresh = False
            elif button == "hazard":
                self.hazard = not self.hazard
                if self.hazard:
                    self.turn_signal = "off"
                detail = "双闪警示灯开启" if self.hazard else "双闪警示灯关闭"
                need_refresh = False
            elif button == "low_beam":
                self.low_beam = not self.low_beam
                if not self.low_beam:
                    self.high_beam = False
                detail = "近光灯开启" if self.low_beam else "大灯关闭"
            elif button == "high_beam":
                self.high_beam = not self.high_beam
                if self.high_beam:
                    self.low_beam = True
                detail = "远光灯开启" if self.high_beam else "切换回近光灯"
            elif button == "pass_beam":
                self.pass_beam = (action == "down") if action in ("down", "up") else not self.pass_beam
                detail = "超车灯 PASS 闪灯" if self.pass_beam else "超车灯松开"
            elif button == "horn":
                self.horn_active = (action == "down") if action in ("down", "up") else True
                detail = "喇叭鸣笛" if self.horn_active else "喇叭松开"
                need_refresh = False
            elif button == "mode_up":
                self.ride_mode = min(3, self.ride_mode + 1)
                if not self._safety_interlock_reason():
                    self.gear_parking = False
                self.push_mode = False
                detail = f"升档 -> MODE {self.ride_mode}"
            elif button == "mode_down":
                self.ride_mode = max(1, self.ride_mode - 1)
                if not self._safety_interlock_reason():
                    self.gear_parking = False
                self.push_mode = False
                detail = f"降档 -> MODE {self.ride_mode}"
            elif button == "cruise":
                if self.gear_parking or self.raw_speed_kmh <= 0:
                    self.cruise = False
                    detail = "需在行驶状态下开启定速巡航"
                else:
                    self.cruise = not self.cruise
                    detail = f"定速巡航已锁定 {self.raw_speed_kmh:.0f} km/h" if self.cruise else "定速巡航已取消"
                need_refresh = False
            elif button == "custom_key":
                # Custom key cycles SmartCluster power/music/nav or toggles cruise
                order = ["power", "music", "nav"]
                nxt = order[(order.index(self.tft_page) + 1) % len(order)] if self.tft_page in order else "power"
                self.tft_page = nxt
                detail = f"自定义键 -> 切换左屏至 {nxt}"
            elif button == "media_short":
                idx = (page_cycle.index(self.tft_page) + 1) % len(page_cycle) if self.tft_page in page_cycle else 0
                self.tft_page = page_cycle[idx]
                detail = f"多媒体键短按翻页 -> {self.tft_page}"
            elif button == "media_long":
                self.seat_open = False
                self.tft_page = "power"
                detail = "多媒体键长按 -> 跳过/关闭并返回功率面板"
            elif button == "media_play":
                self.tft_page = "music"
                detail = self._apply_music_action("play_pause", "播放/暂停键")
            elif button == "media_prev":
                self.tft_page = "music"
                detail = self._apply_music_action("prev", "上一曲键")
            elif button == "media_next":
                self.tft_page = "music"
                detail = self._apply_music_action("next", "下一曲键")
            elif button == "vol_up":
                detail = self._apply_music_action("vol_up", "音量+键")
                need_refresh = False
            elif button == "vol_down":
                detail = self._apply_music_action("vol_down", "音量-键")
                need_refresh = False
            elif button == "seat_open":
                self.seat_open = not self.seat_open
                self.tft_page = "seat" if self.seat_open else "power"
                detail = "坐桶已弹开 (左屏切至原生「座桶未关闭」提示)" if self.seat_open else "坐桶已关闭 (返回功率面板)"
            elif button == "push_assist":
                self.push_mode = not self.push_mode
                if self.push_mode:
                    self.gear_parking = False
                    self.cruise = False
                detail = "推行辅助开启 (真实 ARM 限速 5 km/h)" if self.push_mode else "推行辅助关闭"
            elif button == "brake":
                pressed = (action == "down") if action in ("down", "up") else not self.brake_active
                self.brake_active = pressed
                if pressed:
                    self.cruise = False
                    if self.power_w >= 0:
                        self._pre_brake_power = self.power_w
                    self.power_w = -240
                    detail = "刹把捏合 -> 触发动能回收 (-240W, 巡航解除)"
                else:
                    self.power_w = max(0, self._pre_brake_power)
                    detail = f"刹把松开 -> 恢复输出 ({self.power_w}W)"
            elif button == "tcs_toggle":
                self.tcs_enabled = not self.tcs_enabled
                detail = f"TCS 牵引力控制 -> {'ON' if self.tcs_enabled else 'OFF'}"
            elif button == "abs_toggle":
                self.abs_enabled = not self.abs_enabled
                detail = f"ABS 防抱死 -> {'ON' if self.abs_enabled else 'OFF'}"
            elif button.startswith("throttle_"):
                spd = float(button.split("_", 1)[1])
                self.gear_parking = False
                self.brake_active = False
                self.raw_speed_kmh = spd
                self.power_w = int(spd * 28) if spd > 0 else 0
                detail = f"转把油门 -> {spd:.0f} km/h ({self.power_w}W)"
            else:
                raise ValueError(f"Unknown button: {button}")

            ts = time.strftime("%H:%M:%S")
            self.key_events.append({"time": ts, "button": button, "action": action, "detail": detail})
            self.key_events = self.key_events[-20:]
            if need_refresh:
                self._refresh_outputs()
            return {"event": self.key_events[-1], "state": self.snapshot()}

    def _reset_pin_entry(self, mode: int = 1) -> None:
        self.pin_mode = mode
        self.pin_cursor = 0
        self.pin_digits = [0, 0xB, 0xB, 0xB]
        self.pin_status = 0
        self.pin_seconds = 30

    def _pin_adjust_digit(self, delta: int) -> str:
        if self.pin_status == 1:
            # Start fresh after a wrong-PIN error banner
            self.pin_status = 0
            self.pin_cursor = 0
            self.pin_digits = [0, 0xB, 0xB, 0xB]
        cur = self.pin_digits[self.pin_cursor]
        if cur > 9:
            cur = 0
        nxt = (cur + delta) % 10
        self.pin_digits[self.pin_cursor] = nxt
        return f"密码第 {self.pin_cursor + 1} 位 -> {nxt}"

    def _pin_confirm_or_advance(self) -> str:
        if self.pin_status == 1:
            self.pin_status = 0
            self.pin_cursor = 0
            self.pin_digits = [0, 0xB, 0xB, 0xB]
            return "重新开始输入密码 (第 1 位)"
        if self.pin_digits[self.pin_cursor] > 9:
            self.pin_digits[self.pin_cursor] = 0
        if self.pin_cursor < 3:
            self.pin_cursor += 1
            if self.pin_digits[self.pin_cursor] > 9:
                self.pin_digits[self.pin_cursor] = 0
            return f"密码进位 -> 第 {self.pin_cursor + 1} 位 (当前数字 {self.pin_digits[self.pin_cursor]})"
        # Cursor == 3 -> Verify 4-digit PIN (default 1234)
        entered = list(self.pin_digits)
        if entered == self.pin_target:
            self.pin_error_num = 0
            self.pin_status = 0
            self.head_locked = False
            if self.pin_mode == 6:
                self.seat_open = True
                self.tft_page = "seat"
                self._reset_pin_entry(1)
                return "座桶密码校验通过 (1234) -> 座桶已弹开"
            self.tft_page = "power"
            self._reset_pin_entry(1)
            return "开机密码校验通过 (1234) -> 解锁成功，进入功率面板"
        self.pin_error_num = min(5, self.pin_error_num + 1)
        self.pin_status = 1
        self.pin_cursor = 0
        self.pin_digits = [0xB, 0xB, 0xB, 0xB]
        return f"密码错误 ({''.join(str(x) for x in entered)} ≠ 1234, 第 {self.pin_error_num} 次错误)"

    def handle_physical_key(self, key: str, gesture: str = "click") -> Dict[str, Any]:
        """Dispatch a REAL physical handlebar key + gesture (click / double / triple / long / down / up)."""
        tracks = ["Night Ride - Synth", "Electric Breeze", "City Synth", "City Cruise"]
        nav_pages = ["power", "music", "nav", "pin", "qr", "alert", "seat"]
        with self.lock:
            detail = ""
            need_refresh = True

            # Power key works even when powered OFF
            if key == "power":
                if not self.power_on:
                    self.power_on = True
                    self.head_locked = False
                    self.gear_parking = True
                    detail = f"开机键 ({gesture}) -> 整车通电开机 (解锁龙头锁, P档)"
                elif self.tft_page == "pin":
                    if gesture == "long":
                        self.tft_page = "power"
                        self._reset_pin_entry(1)
                        detail = "开机键长按 -> 退出密码锁页"
                    else:
                        detail = f"开机键单击 -> {self._pin_confirm_or_advance()}"
                elif gesture == "long":
                    self.power_on = False
                    self.head_locked = True
                    self.gear_parking = True
                    self.cruise = False
                    self.raw_speed_kmh = 0.0
                    self.power_w = 0
                    detail = "开机键长按 -> 整车关机熄屏并上龙头锁"
                elif gesture == "double" or (gesture == "click" and self.brake_active):
                    self.seat_open = not self.seat_open
                    self.tft_page = "seat" if self.seat_open else "power"
                    how = "捏刹把+开机键" if self.brake_active else "开机键双击"
                    detail = f"{how} -> {'座桶已弹开 (open bucket by AUTO key)' if self.seat_open else '座桶已关闭'}"
                else:
                    self.push_mode = False
                    if self.gear_parking:
                        interlock = self._safety_interlock_reason()
                        if interlock:
                            detail = f"开机键单击 -> 无法进入 READY：{interlock}"
                        else:
                            self.gear_parking = False
                            detail = f"开机键单击 -> 进入 READY 行驶 (MODE {self.ride_mode})"
                    else:
                        self.gear_parking = True
                        self.cruise = False
                        detail = "开机键单击 -> 切入 P档驻车"

            elif not self.power_on:
                detail = f"整车已关机，[{key}] 按键无效 (请按开机键或刷 NFC 卡开机)"
                need_refresh = False

            elif key == "multifunction":
                if self.tft_emu is not None and not self.tft_emu._is_v342() and (
                    self.tft_page in ("power", "music", "nav") or self.tft_emu.is_menu_open()
                ):
                    code_map = {"click": 1, "double": 2, "triple": 3, "long": 6}
                    mc = code_map.get(gesture, 1)
                    need_refresh, detail = self._dispatch_tft_multifunction(gesture, mc)
                elif gesture == "click":
                    if self.tft_page == "call":
                        self.incoming_call = False
                        detail = "多功能按键单击 -> 已接听蓝牙来电"
                    elif self.tft_page == "music":
                        detail = self._apply_music_action("play_pause", "多功能按键单击")
                    else:
                        idx = (nav_pages.index(self.tft_page) + 1) % len(nav_pages) if self.tft_page in nav_pages else 0
                        self.tft_page = nav_pages[idx]
                        if self.tft_page == "pin":
                            self._reset_pin_entry(1)
                        detail = f"多功能按键单击 -> 翻页至 {self.tft_page}"
                elif gesture == "double":
                    self.tft_page = "music"
                    detail = self._apply_music_action("next", "多功能按键双击")
                elif gesture == "triple":
                    if self.tft_page == "music":
                        detail = self._apply_music_action("prev", "多功能按键三击")
                    else:
                        self.tft_page = "nav"
                        detail = "多功能按键三击 -> 快捷切至导航页 (nav)"
                elif gesture == "long":
                    if self.tft_page == "call":
                        self.incoming_call = False
                        self.tft_page = "power"
                        detail = "多功能按键长按 -> 挂断来电并返回功率面板"
                    elif self.tft_page == "music":
                        detail = self._apply_music_action("exit", "多功能按键长按")
                    else:
                        self.seat_open = False
                        self.tft_page = "power"
                        detail = "多功能按键长按 -> 关闭/跳过并返回功率面板"

            elif key in ("plus", "minus"):
                delta = 1 if key == "plus" else -1
                sym = "+" if key == "plus" else "-"
                if self.tft_page == "pin":
                    detail = f"[{sym}] 键 ({gesture}) -> {self._pin_adjust_digit(delta)}"
                elif self.tft_page == "music":
                    if gesture == "long":
                        detail = self._apply_music_action("next" if delta > 0 else "prev", f"[{sym}] 键长按")
                    else:
                        detail = self._apply_music_action("vol_up" if delta > 0 else "vol_down", f"[{sym}] 键单击")
                        need_refresh = False
                else:
                    if delta < 0 and not self.gear_parking and self.ride_mode == 1 and not self.push_mode and self.raw_speed_kmh <= 5.0:
                        if not self._safety_interlock_reason():
                            self.push_mode = True
                            self.reverse_mode = False
                            self.cruise = False
                            detail = "[-] 键 (车速≤5km/h) -> 进入 A 档 (助力推行模式，限速 5 km/h)"
                        else:
                            detail = f"[-] 键 -> 无法进入 A 档：{self._safety_interlock_reason()}"
                    elif delta > 0 and self.push_mode:
                        self.push_mode = False
                        self.ride_mode = 1
                        detail = "[+] 键 -> 退出 A 档 (助力推行) -> 回到 MODE 1"
                    else:
                        self.push_mode = False
                        self.ride_mode = max(1, min(3, self.ride_mode + delta))
                        p_hint = " (仍在P档，按开机键解除P档)" if self.gear_parking else ""
                        detail = f"[{sym}] 键 -> 切换至 MODE {self.ride_mode}{p_hint}"

            elif key == "custom":
                # Manual p.14: 定速巡航键 — 骑行中短按开启/取消定速巡航；长按按住进入倒车模式(R)，松开退出倒车！
                if self.tft_page == "pin":
                    if gesture == "long":
                        self.tft_page = "power"
                        self._reset_pin_entry(1)
                        detail = "巡航键长按 -> 退出密码锁"
                    else:
                        detail = f"巡航键单击 -> {self._pin_confirm_or_advance()}"
                elif gesture == "up":
                    if self.reverse_mode:
                        self.reverse_mode = False
                        self.raw_speed_kmh = 0.0
                        self.power_w = 0
                        detail = "松开巡航/倒车键 -> 退出 R 档 (倒车模式)"
                    else:
                        need_refresh = False
                        detail = "巡航/倒车键松开"
                elif gesture == "long":
                    interlock = self._safety_interlock_reason()
                    if interlock:
                        detail = f"巡航/倒车键长按 -> 无法进入倒车模式：{interlock}"
                    elif self.gear_parking:
                        detail = "巡航/倒车键长按 -> 请先按开机键解除 P 档后再进入 R 档倒车"
                    else:
                        self.reverse_mode = True
                        self.push_mode = False
                        self.cruise = False
                        self.raw_speed_kmh = min(self.raw_speed_kmh, 3.0)
                        detail = "巡航/倒车键长按按住 -> 进入 R 档倒车模式 (松开即退出，限速 3 km/h)"
                else:
                    if not self.gear_parking and self.raw_speed_kmh > 0 and not self.reverse_mode and not self.brake_active:
                        self.cruise = not self.cruise
                        detail = f"定速巡航键单击 -> 开启定速巡航 (锁定 {self.raw_speed_kmh:.0f} km/h)" if self.cruise else "定速巡航键单击 -> 取消定速巡航"
                    else:
                        self.cruise = False
                        detail = "定速巡航键单击 -> 仅骑行中 (READY 且车速 > 0) 可开启定速巡航"

            elif key == "auto_lamp":
                self.auto_headlight = not self.auto_headlight
                if self.auto_headlight:
                    self.low_beam = self.ambient_lux < 250
                    self.high_beam = False
                detail = f"自动灯光开关 -> {'开启 (跟随光敏自动控制近光)' if self.auto_headlight else '关闭'}"

            elif key == "beam":
                # 3-position headlight cycle: OFF -> Low Beam -> High Beam -> OFF
                if not self.low_beam and not self.high_beam:
                    self.low_beam = True
                    detail = "大灯拨片 -> 近光灯开启"
                elif self.low_beam and not self.high_beam:
                    self.high_beam = True
                    detail = "大灯拨片 -> 远光灯开启"
                else:
                    self.low_beam = False
                    self.high_beam = False
                    detail = "大灯拨片 -> 大灯关闭"

            elif key == "pass":
                self.pass_beam = (gesture == "down") if gesture in ("down", "up") else not self.pass_beam
                detail = "超车灯 PASS 按下" if self.pass_beam else "超车灯 PASS 松开"

            elif key == "turn_left":
                self.hazard = False
                self.turn_signal = "off" if self.turn_signal == "left" else "left"
                detail = "转向拨杆 -> 左转向开启 (ARM 0x1DBE0 闪烁)" if self.turn_signal == "left" else "转向拨杆 -> 回中"
            elif key == "turn_right":
                self.hazard = False
                self.turn_signal = "off" if self.turn_signal == "right" else "right"
                detail = "转向拨杆 -> 右转向开启 (ARM 0x1DBE0 闪烁)" if self.turn_signal == "right" else "转向拨杆 -> 回中"
            elif key == "turn_center":
                self.turn_signal = "off"
                self.hazard = False
                detail = "转向拨杆按压回中 -> 转向/双闪关闭"
            elif key == "hazard":
                self.hazard = not self.hazard
                if self.hazard:
                    self.turn_signal = "off"
                detail = "双闪键 -> 开启双闪 (ARM 0x1DBE0 闪烁)" if self.hazard else "双闪键 -> 关闭双闪"
            elif key == "horn":
                self.horn_active = (gesture == "down") if gesture in ("down", "up") else True
                detail = "喇叭键按下" if self.horn_active else "喇叭键松开"
                need_refresh = False
            elif key == "brake":
                pressed = (gesture == "down") if gesture in ("down", "up") else not self.brake_active
                self.brake_active = pressed
                if pressed:
                    self.cruise = False
                    self.reverse_mode = False
                    if self.power_w >= 0:
                        self._pre_brake_power = self.power_w
                    if self.raw_speed_kmh > 2.0:
                        self.power_w = -180
                        detail = "刹把捏合 (刹车断电低电平) -> 切断驱动 + 触发 EABS 动能回收 (-180W，解除巡航)"
                    else:
                        self.power_w = 0
                        detail = "刹把捏合 (刹车断电低电平) -> 电机断电保护 (静止无能量回收)"
                else:
                    self.power_w = 0
                    detail = "刹把松开 -> 解除刹车断电"
            else:
                raise ValueError(f"Unknown physical key: {key}")

            ts = time.strftime("%H:%M:%S")
            self.key_events.append({"time": ts, "button": f"{key}:{gesture}", "action": gesture, "detail": detail})
            self.key_events = self.key_events[-20:]
            if need_refresh:
                self._refresh_outputs()
            return {"event": self.key_events[-1], "state": self.snapshot()}

    def send_ble(self, hex_frame: str) -> Dict[str, Any]:
        with self.lock:
            if self.dis_ops is None:
                raise ValueError("No DIS firmware loaded")
            cleaned = "".join(hex_frame.split())
            raw = bytes.fromhex(cleaned)
            reply = self.dis_ops.send_ble_frame(raw)
            self._mirror_v14_config_to_live()
            rec = {
                "tx": raw.hex().upper(),
                "rx": reply.hex().upper() if reply else "<no reply / unsupported>",
            }
            self.ble_history.append(rec)
            self.ble_history = self.ble_history[-30:]
            self._refresh_outputs()
            return {"exchange": rec, "state": self.snapshot()}

    def set_f7_unlock(self, enable: bool) -> Dict[str, Any]:
        # Real v14 DisplayCap F7 frame: 5A A5 03 3E 01 70 F7 02 <01|00> A5
        frame = bytes([0x5A, 0xA5, 0x03, 0x3E, 0x01, 0x70, 0xF7, 0x02, 1 if enable else 0, 0xA5])
        return self.send_ble(frame.hex())

    def set_f1_lighting(self, req: F1Req) -> Dict[str, Any]:
        p_packed = ((req.p_mode & 0x07) | (((max(1, min(16, req.p_hz)) - 1) & 0x0F) << 3)) & 0xFF
        r_packed = ((req.r_mode & 0x07) | (((max(1, min(16, req.r_hz)) - 1) & 0x0F) << 3)) & 0xFF
        payload = (
            bytes([0x04, p_packed])
            + _parse_hex_color(req.p_c1)
            + _parse_hex_color(req.p_c2)
            + bytes([r_packed])
            + _parse_hex_color(req.r_c1)
            + _parse_hex_color(req.r_c2)
            + bytes([0xA5])
        )
        frame = bytes([0x5A, 0xA5, len(payload), 0x3E, 0x01, 0x70, 0xF1]) + payload
        return self.send_ble(frame.hex())

    # 此功能并不代表可通刷,仅固件校验
    def check_car_type(self, sn_prefix: str) -> Dict[str, Any]:
        with self.lock:
            if self.dis_ops is None:
                raise ValueError("No DIS firmware loaded")
            return self.dis_ops.check_car_type(sn_prefix)

    # 此功能并不代表可通刷,仅固件校验
    def test_iap(self, target_name: str) -> Dict[str, Any]:
        with self.lock:
            if self.dis_ops is None:
                raise ValueError("No DIS firmware loaded")
            path = self._resolve_path(target_name)
            raw = path.read_bytes()
            if raw.startswith(b"RAW"):
                raw = tea_encrypt(raw)
            return self.dis_ops.test_iap_header(raw, target_name=target_name)

    def send_console(self, text: str) -> Dict[str, Any]:
        with self.lock:
            if self.dis_emu is None:
                raise ValueError("No DIS firmware loaded")
            self.dis_emu.send_console(text if text.endswith("\n") else text + "\n")
            if self.dis_booted:
                self.dis_emu.step_ms(50)
            return self.snapshot()

    def render_tft_png(self, page: Optional[str] = None) -> bytes:
        with self.lock:
            if self.tft_emu is None:
                raise ValueError("No TFT firmware loaded")
            disp_spd = float(self.last_speed_eval.get("display_kmh", self.raw_speed_kmh))
            clamped = bool(self.last_speed_eval.get("clamped", False))
            gear = "PUSH" if self.push_mode else ("P" if self.gear_parking else "D")
            leds = self.dis_emu.rgb_leds if self.dis_emu else None
            use_page = page if page in TFT_VIEWS else self.tft_page
            if use_page != self.tft_page:
                self.tft_page = use_page
                if use_page == "pin":
                    self._reset_pin_entry(1)
                    self._refresh_outputs()
            return self.tft_emu.render_png(
                display_speed_kmh=disp_spd,
                raw_speed_kmh=self.raw_speed_kmh,
                gear=gear,
                clamped=clamped,
                rgb_leds=leds,
                page=use_page,
            )

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            dis_info: Dict[str, Any] = {}
            if self.dis_emu and self.dis_ops:
                t_ms = int((time.monotonic() - self._start_wall) * 1000)
                if self.rtos_live:
                    rgb = list(self.dis_emu.rgb_leds[0]) if self.power_on else [0, 0, 0]
                    leds = [rgb] * 4
                    pwm_map = self._build_live_pwm_dict() if self.power_on else {k: 0 for _, k in self.dis_ops._IND_DISP_IDS}
                else:
                    hw = self._sample_hw_indicators(t_ms)
                    rgb = hw["rgb"]
                    leds = hw["rgb_leds"]
                    pwm_map = hw["pwm"]
                dis_info = {
                    "name": self.dis_emu.fw.name,
                    "family": self.dis_ops.profile.family,
                    "tag": self.dis_emu.fw.tag,
                    "version": self.dis_emu.fw.version_string,
                    "crc_valid": self.dis_emu.fw.crc_valid,
                    "has_lighting_v14": self.dis_ops.profile.has_lighting_v14,
                    "booted": self.dis_booted,
                    "rtos_live": self.rtos_live,
                    "fsm_state": (
                        self.dis_emu.uc.mem_read((self._live_rtos_cfg() or LIVE_RTOS_CFG["MZMIX2024"])["fsm_va"], 1)[0]
                        if self.rtos_live else None
                    ),
                    "stats": {
                        "insns": self.dis_emu.total_insns,
                        "sim_time_ms": self.dis_emu.sim_time_ms,
                        "systick": self.dis_emu.core.systick_count,
                        "pendsv": self.dis_emu.core.pendsv_count,
                        "irq": self.dis_emu.core.irq_count,
                        "dma": self.dis_emu.dma_transfers,
                        "flash_reads": self.dis_emu.spi_flash.read_count,
                        "flash_writes": self.dis_emu.spi_flash.write_count,
                        "ota_committed": self.dis_emu.spi_flash.ota_magic_seen,
                    },
                    "rtt_log": self.dis_emu.full_log,
                    "rgb": rgb,
                    "rgb_leds": leds,
                    "pwm": pwm_map,
                    "f1_config": self.dis_ops.get_f1_config(),
                    "speed_eval": self.last_speed_eval,
                    "seglcd": self._read_live_seglcd() if self.rtos_live else self.last_seglcd,
                    "uart_tx_recent": list(self._live_uart_recent[-8:]),
                }

            tft_info: Dict[str, Any] = {}
            if self.tft_emu:
                st = self.tft_emu.last_state
                tft_info = {
                    "name": st.firmware_name,
                    "version": st.version_string,
                    "md5_valid": st.md5_valid,
                    "has_power_panel_v17": st.has_power_panel_v17,
                    "active_page": st.active_page,
                    "volt_text": st.volt_text,
                    "amp_text": st.amp_text,
                    "volt_valid": st.volt_valid,
                    "uart_polls": st.uart_polls,
                    "uart_rx_accepted": st.uart_rx_accepted,
                    "blit_count": st.blit_count,
                    "real_lvgl": st.real_lvgl,
                }

            return {
                "telemetry": {
                    "raw_speed_kmh": self.raw_speed_kmh,
                    "push_mode": self.push_mode,
                    "reverse_mode": self.reverse_mode,
                    "gear_parking": self.gear_parking,
                    "ride_mode": self.ride_mode,
                    "voltage_v": self.voltage_v,
                    "power_w": self.power_w,
                    "inject_uart_voltage": self.inject_uart_voltage,
                    "tft_page": self.tft_page,
                },
                "buttons": {
                    "power_on": self.power_on,
                    "turn_signal": self.turn_signal,
                    "hazard": self.hazard,
                    "low_beam": self.low_beam,
                    "high_beam": self.high_beam,
                    "pass_beam": self.pass_beam,
                    "horn_active": self.horn_active,
                    "cruise": self.cruise,
                    "brake_active": self.brake_active,
                    "seat_open": self.seat_open,
                    "tcs_enabled": self.tcs_enabled,
                    "abs_enabled": self.abs_enabled,
                    "media_playing": self.media_playing,
                    "media_volume": self.media_volume,
                },
                "music": {
                    "connected": self.media_connected,
                    "playing": self.media_playing,
                    "title": self.media_title if self.media_connected else "未播放音乐",
                    "artist": self.media_artist if self.media_connected else "",
                    "volume": self.media_volume,
                    "track_idx": self.media_track_idx,
                    "last_avrcp": self.media_last_avrcp,
                },
                "sensors": {
                    "kickstand_down": self.kickstand_down,
                    "seat_occupied": self.seat_occupied,
                    "seat_interlock_enabled": self.seat_interlock_enabled,
                    "head_locked": self.head_locked,
                    "charger_state": self.charger_state,
                    "ambient_lux": self.ambient_lux,
                    "auto_headlight": self.auto_headlight,
                    "imu_state": self.imu_state,
                    "battery_temp_c": self.battery_temp_c,
                    "fault_active": self.fault_active,
                    "ble_connected": self.ble_connected,
                    "incoming_call": self.incoming_call,
                    "tcs_enabled": self.tcs_enabled,
                    "abs_enabled": self.abs_enabled,
                    "tpms_enabled": self.tpms_enabled,
                    "tpms_front_bar": self.tpms_front_bar,
                    "tpms_rear_bar": self.tpms_rear_bar,
                    "tpms_alert": self.tpms_alert,
                    "gsm_signal": self.gsm_signal,
                    "gps_signal": self.gps_signal,
                    "weather_enabled": self.weather_enabled,
                    "weather_type": self.weather_type,
                    "weather_temp_c": self.weather_temp_c,
                    "nos_status": self.nos_status,
                    "nos_pct": int(round(self.nos_pct)),
                    "ext_params": dict(self.ext_params),
                    "interlock_reason": self._safety_interlock_reason(),
                },
                "pin": {
                    "mode": self.pin_mode,
                    "cursor": self.pin_cursor,
                    "digits": self.pin_digits,
                    "status": self.pin_status,
                    "error_num": self.pin_error_num,
                    "demo_code": "1234",
                },
                "key_events": self.key_events,
                "dis": dis_info,
                "tft": tft_info,
                "ble_history": self.ble_history,
            }


def create_app(assets_dir: Optional[Path] = None, live_rtos: bool = False) -> FastAPI:
    app = FastAPI(title="EV Cluster PC Firmware Emulator", version="1.0.0")
    session = EmulatorSession(assets_dir=assets_dir, live_rtos=live_rtos)
    app.state.session = session

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (WEB_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/api/firmwares")
    def list_firmwares():
        return {"firmwares": list(session.catalog().values())}

    @app.get("/api/state")
    def get_state():
        return session.snapshot()

    @app.post("/api/dis/load")
    def load_dis(req: LoadFirmwareReq):
        try:
            return session.load_dis(req.name, boot=req.boot, boot_ms=req.boot_ms)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/dis/boot")
    def boot_dis(boot_ms: int = 2500):
        try:
            return session.boot_dis(boot_ms=boot_ms)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/tft/load")
    def load_tft(req: LoadFirmwareReq):
        try:
            return session.load_tft(req.name)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/telemetry")
    def update_telemetry(req: TelemetryReq):
        try:
            return session.set_telemetry(req)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/ble/send")
    def send_ble(req: BleFrameReq):
        try:
            return session.send_ble(req.hex_frame)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/ble/f7")
    def toggle_f7(req: F7Req):
        try:
            return session.set_f7_unlock(req.enable)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/ble/f1")
    def apply_f1(req: F1Req):
        try:
            return session.set_f1_lighting(req)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    # 此功能并不代表可通刷,仅固件校验
    @app.post("/api/car_type")
    def car_type(req: CarTypeReq):
        try:
            return session.check_car_type(req.sn_prefix)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    # 此功能并不代表可通刷,仅固件校验
    @app.post("/api/iap/test")
    def iap_test(req: IapTestReq):
        try:
            return session.test_iap(req.target_name)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/console")
    def console_send(req: ConsoleReq):
        try:
            return session.send_console(req.text)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/upload")
    async def upload_firmware(file: UploadFile = File(...)):
        data = await file.read()
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing filename")
        session.upload_dir.mkdir(parents=True, exist_ok=True)
        dest = session.upload_dir / Path(file.filename).name
        dest.write_bytes(data)
        try:
            fw = load_firmware(dest)
        except Exception as e:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Invalid firmware: {e}")
        with session.lock:
            session.custom_assets[dest.name] = dest
        state = None
        if fw.kind == "DIS":
            state = session.load_dis(dest.name, boot=False)
        elif fw.kind == "TFT":
            state = session.load_tft(dest.name)
        return {
            "name": dest.name,
            "kind": fw.kind,
            "tag": fw.tag,
            "version": fw.version_string,
            "crc_valid": fw.crc_valid,
            "state": state,
        }

    @app.post("/api/button")
    def press_button(req: ButtonReq):
        try:
            return session.handle_button(req.button, req.action)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/music")
    def control_music(req: MusicReq):
        try:
            return session.set_music(req)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/key")
    def physical_key(req: PhysicalKeyReq):
        try:
            return session.handle_physical_key(req.key, req.gesture)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/gpio_key")
    def gpio_key(req: GpioKeyReq):
        try:
            return session.handle_gpio_key(req.key, req.pressed)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/rtos/start")
    def rtos_start():
        try:
            return session.start_live_rtos()
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/rtos/stop")
    def rtos_stop():
        session.stop_live_rtos()
        return session.snapshot()

    @app.post("/api/sensors")
    def update_sensors(req: SensorReq):
        try:
            return session.set_sensors(req)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/api/seglcd/boot_anim")
    def seglcd_boot_anim():
        return session.get_seglcd_boot_anim()

    @app.get("/api/rgb")
    def get_rgb():
        return session.sample_rgb()

    @app.get("/api/tft/frame.png")
    def tft_frame_png(page: Optional[str] = None):
        try:
            png = session.render_tft_png(page=page)
            return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-store"})
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.websocket("/ws/io")
    async def ws_io(websocket: WebSocket):
        """Full-duplex 30 FPS hardware I/O WebSocket:
        - RX: zero-debounce raw key down/up & telemetry straight into firmware
        - TX: ~30 FPS RGB/PWM/SegLCD/status push + on-change base64 TFT PNG (eliminates /api/rgb & /api/tft/frame.png polling!)
        """
        await websocket.accept()
        stop_evt = asyncio.Event()

        async def rx_loop() -> None:
            try:
                while not stop_evt.is_set():
                    msg = await websocket.receive_json()
                    mtype = msg.get("type")
                    if mtype == "gpio_key":
                        key = str(msg.get("key", ""))
                        pressed = bool(msg.get("pressed", False))
                        session.handle_gpio_key(key, pressed)
                    elif mtype == "telemetry":
                        req = TelemetryReq(**{k: v for k, v in msg.items() if k != "type"})
                        session.set_telemetry(req)
            except (WebSocketDisconnect, Exception):
                stop_evt.set()

        async def tx_loop() -> None:
            last_tft_rev = -1
            last_seg_hex = None
            frame_idx = 0
            try:
                while not stop_evt.is_set():
                    frame = session.sample_rgb()
                    frame_idx += 1
                    # Keep 30 FPS packets compact: send full seglcd only on change, rtt_tail at ~3 Hz
                    seg = frame.get("seglcd")
                    if isinstance(seg, dict):
                        sh = seg.get("ram_hex")
                        if sh and sh == last_seg_hex:
                            frame.pop("seglcd", None)
                        else:
                            last_seg_hex = sh
                    if frame_idx % 10 != 1:
                        frame.pop("rtt_tail", None)
                        frame.pop("uart_tx_recent", None)

                    cur_rev = frame.get("tft_rev")
                    music_anim_tick = (
                        session.tft_page == "music"
                        and session.media_connected
                        and session.media_playing
                        and (frame_idx % 3 == 0)
                    )
                    if session.tft_emu is not None and (
                        (isinstance(cur_rev, int) and cur_rev != last_tft_rev) or music_anim_tick
                    ):
                        try:
                            png = session.render_tft_png(page=frame.get("tft_page"))
                            frame["tft_png_b64"] = base64.b64encode(png).decode("ascii")
                            if isinstance(cur_rev, int):
                                last_tft_rev = cur_rev
                        except Exception:
                            pass

                    frame["type"] = "frame"
                    await websocket.send_json(frame)
                    await asyncio.sleep(0.033)
            except (WebSocketDisconnect, Exception):
                stop_evt.set()

        rx_task = asyncio.create_task(rx_loop())
        tx_task = asyncio.create_task(tx_loop())
        try:
            await asyncio.wait({rx_task, tx_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stop_evt.set()
            rx_task.cancel()
            tx_task.cancel()

    return app

