"""Key test suite for EV Cluster PC Firmware Emulator (ACM32F403 DIS + BES2600 TFT)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cluster_emu.dis_emu import DisEmulator
from cluster_emu.dis_ops import DisOperations
from cluster_emu.firmware import DEFAULT_ASSETS_DIR, discover_assets, load_firmware, tea_decrypt, tea_encrypt
from cluster_emu.tft_emu import TftEmulator
from cluster_emu.web.server import create_app


def _find_asset(*candidates: str) -> Path | None:
    assets_dir = Path(os.environ.get("EMU_ASSETS_DIR", str(DEFAULT_ASSETS_DIR)))
    found = discover_assets(assets_dir)
    for name in candidates:
        if name in found:
            return found[name]
    return None


def test_tea_crypto_roundtrip():
    """Verify TEA encrypt/decrypt container roundtrip works without external firmware files."""
    sample = b"RAW_TEST_HEADER_" + bytes(range(64))
    enc = tea_encrypt(sample)
    dec = tea_decrypt(enc)
    assert dec[: len(sample)] == sample


def test_web_app_starts_without_assets(tmp_path):
    """Verify FastAPI server & WebSocket /ws/io boot cleanly even when assets dir is empty."""
    app = create_app(assets_dir=tmp_path, live_rtos=False)
    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    assert client.get("/api/firmwares").json() == {"firmwares": []}
    with client.websocket_connect("/ws/io") as ws:
        ws.send_json({"type": "gpio_key", "key": "horn", "pressed": False})


def test_dis_boot_and_seglcd_speed_clamp():
    """Verify ACM32F403 DIS FreeRTOS boot, real ARM speed clamp, and 20-byte SegLCD RAM."""
    dis_path = _find_asset(
        "DIS_v601_v4_Lighting_BLE_v14_Settings_TFT_R4_blueEncrypt.bin",
        "DIS_v601_v4_Lighting_BLE_v14_Settings_blueEncrypt.bin",
    )
    if dis_path is None:
        pytest.skip("Requires local DIS firmware asset in ./assets or EMU_ASSETS_DIR")

    fw = load_firmware(dis_path)
    assert fw.kind == "DIS" and fw.crc_valid
    emu = DisEmulator(fw)
    ops = DisOperations(emu)

    clamped = ops.eval_display_speed(45.0)
    assert clamped["display_kmh"] == 25.0
    seg = ops.render_seglcd(display_kmh=25.0, gear_parking=False, ride_mode=2, soc_pct=86)
    assert seg["supported"] is True and seg["lit_bits"] > 0


def test_tft_lvgl_and_v19_settings_menu():
    """Verify BES2600 TFT ARM LVGL framebuffer rendering and practical v19.4 on-screen menu."""
    tft_path = _find_asset(
        "TFT_Z019CYX25E8C8297_v341_practical_v19_4_blueEncrypt.bin",
        "TFT_Z019CYX25E8C8297_v341_power_panel_v17_blueEncrypt.bin",
    )
    if tft_path is None:
        pytest.skip("Requires local TFT firmware asset in ./assets or EMU_ASSETS_DIR")

    tft = TftEmulator(load_firmware(tft_path))
    st = tft.update(voltage_v=52.8, power_w=660, inject_uart_voltage=True, page="power")
    assert st.real_lvgl and st.blit_count > 0
    assert st.volt_text == "52.80V"
    png = tft.render_png()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"

    if tft.has_practical_menu:
        is_open, _ = tft.send_menu_key(6)
        assert is_open is True


def test_live_freertos_ws_gpio_closed_loop():
    """Verify continuous live FreeRTOS + /ws/io raw GPIO -> ARM PWM/UART -> TFT menu closed loop."""
    dis_path = _find_asset("DIS_v601_v4_Lighting_BLE_v14_Settings_TFT_R4_blueEncrypt.bin")
    tft_path = _find_asset("TFT_Z019CYX25E8C8297_v341_practical_v19_4_blueEncrypt.bin")
    if dis_path is None or tft_path is None:
        pytest.skip("Requires local DIS R4 & TFT v19.4 firmware assets in ./assets or EMU_ASSETS_DIR")

    app = create_app(assets_dir=dis_path.parent, live_rtos=True)
    client = TestClient(app)
    try:
        st = client.get("/api/state").json()
        assert st["dis"]["rtos_live"] is True
        png_before = client.get("/api/tft/frame.png").content
        with client.websocket_connect("/ws/io") as ws:
            ws.send_json({"type": "gpio_key", "key": "multifunction", "pressed": True})
            time.sleep(0.9)
            ws.send_json({"type": "gpio_key", "key": "multifunction", "pressed": False})
        for _ in range(18):
            time.sleep(0.1)
            client.get("/api/rgb")
            if app.state.session.tft_emu.is_menu_open():
                break
        assert app.state.session.tft_emu.is_menu_open() is True
        assert client.get("/api/tft/frame.png").content != png_before
    finally:
        client.post("/api/rtos/stop")
