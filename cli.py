#!/usr/bin/env python
"""CLI entry point for EV Cluster PC Firmware Emulator (ACM32F403 DIS + BES2600 TFT)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cluster_emu.dis_emu import DisEmulator
from cluster_emu.dis_ops import DisOperations
from cluster_emu.firmware import DEFAULT_ASSETS_DIR, discover_assets, load_firmware, tea_encrypt
from cluster_emu.tft_emu import TftEmulator


def _resolve_fw(arg: str, assets_dir: Path) -> Path:
    p = Path(arg)
    if p.exists():
        return p
    found = discover_assets(assets_dir)
    if arg in found:
        return found[arg]
    # Partial match convenience
    matches = [path for name, path in found.items() if arg.lower() in name.lower()]
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Firmware not found: {arg!r} (available: {list(found.keys())})")


def cmd_list(args: argparse.Namespace) -> int:
    assets = discover_assets(Path(args.assets))
    print(f"Assets directory: {args.assets} ({len(assets)} firmwares)")
    print("-" * 100)
    print(f"{'Kind':4s} {'CRC':3s} {'Tag':14s} {'Name':56s} {'Version'}")
    print("-" * 100)
    for name, path in assets.items():
        fw = load_firmware(path)
        print(f"{fw.kind:4s} {'OK' if fw.crc_valid else 'ERR':3s} {fw.tag:14s} {name:56s} {fw.version_string}")
    return 0


def cmd_boot(args: argparse.Namespace) -> int:
    path = _resolve_fw(args.firmware, Path(args.assets))
    emu = DisEmulator.from_file(path)
    print(f"[BOOT] {emu.fw.name} | tag={emu.fw.tag} | ver={emu.fw.version_string}")
    emu.step_ms(args.ms)
    print(emu.full_log)
    print(
        f"[STATS] insns={emu.total_insns:,} sim={emu.sim_time_ms}ms "
        f"systick={emu.core.systick_count} pendsv={emu.core.pendsv_count} "
        f"irq={emu.core.irq_count} dma={emu.dma_transfers} "
        f"flash_r={emu.spi_flash.read_count} flash_w={emu.spi_flash.write_count}"
    )
    return 0


def cmd_speed_test(args: argparse.Namespace) -> int:
    assets = discover_assets(Path(args.assets))
    targets = [args.firmware] if args.firmware else [
        n for n in assets if n.startswith("DIS_") or "_DIS_" in n
    ]
    speeds = [18.0, 25.0, 45.0]
    for target in targets:
        path = _resolve_fw(target, Path(args.assets))
        fw = load_firmware(path)
        if fw.kind != "DIS":
            continue
        emu = DisEmulator(fw)
        ops = DisOperations(emu)
        if not ops.profile.has_speed_eval:
            continue
        res = [f"{s:g}->{ops.eval_display_speed(s)['display_kmh']}" for s in speeds]
        push = ops.eval_display_speed(45.0, push_mode=True)["display_kmh"]
        line = f"{emu.fw.name:56s} | {', '.join(res)} | push@45->{push}"
        if ops.profile.has_lighting_v14:
            ops.send_ble_frame(bytes.fromhex("5AA5033E0170F70201A5"))
            after = ops.eval_display_speed(45.0)["display_kmh"]
            line += f" | F7=ON 45->{after}"
        print(line)
    return 0


def cmd_ble_test(args: argparse.Namespace) -> int:
    path = _resolve_fw(args.firmware, Path(args.assets))
    emu = DisEmulator.from_file(path)
    ops = DisOperations(emu)
    frames = args.frames or [
        "5AA5003E0170F7",
        "5AA5033E0170F70201A5",
        "5AA5003E0170F7",
        "5AA5003E0170F1",
    ]
    for hx in frames:
        raw = bytes.fromhex("".join(hx.split()))
        rep = ops.send_ble_frame(raw)
        print(f"TX: {raw.hex().upper()} -> RX: {rep.hex().upper() if rep else '<none>'}")
    print(f"Display @ 45 km/h: {ops.eval_display_speed(45.0)}")
    print(f"RGB LEDs (P-gear={ops.gear_parking}): {ops.render_rgb_leds(tick_ms=500)}")
    return 0


def cmd_iap_test(args: argparse.Namespace) -> int:
    host_path = _resolve_fw(args.host, Path(args.assets))
    emu = DisEmulator.from_file(host_path)
    ops = DisOperations(emu)
    assets = discover_assets(Path(args.assets))
    targets = [args.target] if args.target else list(assets.keys())
    print(f"[HOST] {emu.fw.name} ({ops.profile.family})")
    for t in targets:
        tp = _resolve_fw(t, Path(args.assets))
        raw = tp.read_bytes()
        if raw.startswith(b"RAW"):
            raw = tea_encrypt(raw)
        r = ops.test_iap_header(raw, target_name=tp.name)
        print(
            f"  -> {tp.name:56s} | tag={r['arm_decrypted_tag']:14s} "
            f"| status={r['status_code']:2d} | {r['verdict']}"
        )
    return 0


def cmd_tft_test(args: argparse.Namespace) -> int:
    path = _resolve_fw(args.firmware, Path(args.assets))
    emu = TftEmulator.from_file(path)
    st = emu.update(voltage_v=args.voltage, power_w=args.power, inject_uart_voltage=True)
    print(f"[TFT] {st.firmware_name} | v17={st.has_power_panel_v17} | MD5={'OK' if st.md5_valid else 'ERR'}")
    print(f"      VOLT={st.volt_text}  AMP={st.amp_text}  UART_POLLS={st.uart_polls}  ARM_INSNS={st.arm_insn_count}")
    if args.out:
        png = emu.render_png(display_speed_kmh=args.speed, raw_speed_kmh=args.speed)
        Path(args.out).write_bytes(png)
        print(f"      Saved PNG frame -> {args.out} ({len(png)} bytes)")
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    import uvicorn
    from cluster_emu.web.server import create_app

    live_rtos = not getattr(args, "no_live_rtos", False)
    if live_rtos:
        print("Booting live ACM32F403 FreeRTOS closed-loop hardware emulator (~3.5s)...")
    app = create_app(assets_dir=Path(args.assets), live_rtos=live_rtos)
    print(f"Starting Cluster Firmware Emulator Web UI at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EV Cluster PC Firmware Emulator (ACM32F403 DIS + BES2600 TFT)")
    parser.add_argument("--assets", default=str(DEFAULT_ASSETS_DIR), help="Firmware assets directory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List and verify all firmware .bin assets")

    p_boot = sub.add_parser("boot", help="Full FreeRTOS boot of a DIS firmware with SEGGER RTT logs")
    p_boot.add_argument("firmware", help="DIS firmware name or path")
    p_boot.add_argument("--ms", type=int, default=2500, help="Simulated milliseconds to run")

    p_spd = sub.add_parser("speed-test", help="Run real-ARM speed display & 25 km/h unlock matrix")
    p_spd.add_argument("firmware", nargs="?", default=None, help="Optional single DIS firmware")

    p_ble = sub.add_parser("ble-test", help="Inject real 5A A5 BLE frames into MZMIX2024 Lighting v14")
    p_ble.add_argument("firmware", default="DIS_v601_v4_Lighting_BLE_v14_Settings_TFT_R4_blueEncrypt.bin", nargs="?")
    p_ble.add_argument("--frames", nargs="*", help="Hex 5A A5 frames to inject")

    p_iap = sub.add_parser("iap-test", help="Run real-ARM IAP cross-flash header validation")
    p_iap.add_argument("--host", default="DIS_WMDLB25FKA0960_v601_blueEncrypt.bin")
    p_iap.add_argument("--target", default=None)

    p_tft = sub.add_parser("tft-test", help="Emulate BES2600 TFT firmware & optionally save PNG")
    p_tft.add_argument("firmware", default="TFT_Z019CYX25E8C8297_v341_practical_v19_4_blueEncrypt.bin", nargs="?")
    p_tft.add_argument("--voltage", type=float, default=52.8)
    p_tft.add_argument("--power", type=int, default=660)
    p_tft.add_argument("--speed", type=float, default=45.0)
    p_tft.add_argument("--out", default=None, help="Output PNG path")

    p_web = sub.add_parser("web", help="Launch FastAPI interactive Web Dashboard")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8765)
    p_web.add_argument("--no-live-rtos", action="store_true", help="Disable live background ACM32F403 FreeRTOS loop")

    args = parser.parse_args(argv)
    dispatch = {
        "list": cmd_list,
        "boot": cmd_boot,
        "speed-test": cmd_speed_test,
        "ble-test": cmd_ble_test,
        "iap-test": cmd_iap_test,
        "tft-test": cmd_tft_test,
        "web": cmd_web,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
