"""ACM32F403 DIS (Vehicle Control / Display Unit) full-system Unicorn emulator."""
from __future__ import annotations

import struct
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from unicorn import (
    Uc, UC_ARCH_ARM, UC_MODE_THUMB, UC_MODE_MCLASS,
    UC_HOOK_MEM_READ, UC_HOOK_MEM_WRITE,
    UC_HOOK_MEM_READ_UNMAPPED, UC_HOOK_MEM_WRITE_UNMAPPED,
    UC_PROT_ALL,
)
from unicorn.arm_const import (
    UC_ARM_REG_SP, UC_ARM_REG_MSP, UC_ARM_REG_PSP, UC_ARM_REG_PC,
    UC_ARM_REG_LR, UC_ARM_REG_CONTROL, UC_CPU_ARM_CORTEX_M33,
)

from .cortex_m33 import CortexM33Core
from .firmware import FirmwareImage, load_firmware
from .rtt import SeggerRttBridge
from .spi_flash import VirtualSpiFlash


# ACM32F403 Peripheral Base Addresses
SCU_BASE   = 0x40010800
SPI1_BASE  = 0x40013000
SPI2_BASE  = 0x40020800
SPI3_BASE  = 0x40020C00
DMA_BASE   = 0x40021000
UART1_BASE = 0x40013800
UART2_BASE = 0x40004400
UART3_BASE = 0x40004800
UART4_BASE = 0x40004C00
CAN1_BASE  = 0x40006400
ADC_BASE   = 0x40012400
TIM1_BASE  = 0x40012C00
TIM3_BASE  = 0x40000400
TIM15_BASE = 0x40014000


class DisEmulator:
    """Runs real ACM32F403 DIS firmware (MZMIX2024, F2z 110 Max, F2z 110, etc.) on PC."""

    FLASH_BASE = 0x00000000
    FLASH_SIZE = 0x00200000  # 2MB (covers 512KB flash + 0x00100000 EFC/OTP)
    IMAGE_BASE = 0x00010000  # Decrypted RAW header + payload map here
    SRAM_BASE  = 0x20000000
    SRAM_SIZE  = 0x00040000  # 256KB

    # SCU / PMU / I2C ready bits OR'd before reads
    SCU_READ_OR = {
        0x40010814: 0x80000000,  # SCU CCR2: DIVDONE
        0x40010824: 0x00000200,  # SCU RCHCR: RCHRDY
        0x40010828: 0x00000010,  # SCU XTHCR: XTHRDY
        0x4001082C: 0xC0000000,  # SCU PLLCR: PLLFREE
        0x40002410: 0x00000202,  # PMU ANACR: RC32KRDY | XTL32KRDY
        0x4000540C: 0x00000280,  # I2C1 SR: TXE(0x200) | MTF(0x80), NACK=0, BUSY=0 (SegLCD @ 0x38 ACK)
        0x4000580C: 0x00000280,  # I2C2 SR: TXE(0x200) | MTF(0x80), NACK=0, BUSY=0 (IMU/NFC ACK)
    }

    # ACM32F403 GPIO port IDATA register bases (PA/PB=0x4001F014, PC/PD=0x4001F414, PE/PF=0x4001F814)
    GPIO_IDATA_ADDRS = (0x4001F014, 0x4001F414, 0x4001F814)

    def __init__(
        self,
        firmware: str | Path | FirmwareImage,
        *,
        on_log: Optional[Callable[[str], None]] = None,
        trace_mmio: bool = False,
    ) -> None:
        self.fw = firmware if isinstance(firmware, FirmwareImage) else load_firmware(firmware)
        if self.fw.kind != "DIS":
            raise ValueError(f"Expected DIS firmware, got {self.fw.kind} ({self.fw.name})")

        self.on_log = on_log
        self.trace_mmio = trace_mmio
        self.log_buffer: List[str] = []
        self._log_partial: str = ""

        # Unicorn Cortex-M33 setup
        self.uc = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
        self.uc.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_M33)

        # Map memory regions
        self.uc.mem_map(self.FLASH_BASE, self.FLASH_SIZE, UC_PROT_ALL)
        self.uc.mem_map(self.SRAM_BASE, self.SRAM_SIZE, UC_PROT_ALL)
        self.uc.mem_map(0x40000000, 0x00100000, UC_PROT_ALL)
        self.uc.mem_map(0x50000000, 0x00100000, UC_PROT_ALL)
        self.uc.mem_map(0xE0000000, 0x00100000, UC_PROT_ALL)

        # Load firmware into Flash @ 0x00010000
        self.uc.mem_write(self.IMAGE_BASE, self.fw.plain)
        # Mirror vector table at 0x0 for any early boot lookups
        self.uc.mem_write(0x00000000, self.fw.payload[:0x100])

        # Subsystems
        self.core = CortexM33Core(self.uc, vtor_default=self.IMAGE_BASE + self.fw.payload_offset)
        self.rtt = SeggerRttBridge(self.uc, self.SRAM_BASE, 0x30000)
        self.spi_flash = VirtualSpiFlash()

        # SPI2 (external flash) register state
        self._spi2_rx_byte = 0xFF
        self._spi2_rx_fifo: bytearray = bytearray()
        self._spi2_status: int = 0

        # ACM32F403 DMA controller state (8 channels @ 0x40021100 + ch*0x20)
        self._dma_tc_status: int = 0
        self._dma_saddr = [0] * 8
        self._dma_daddr = [0] * 8
        self._dma_ctrl = [0] * 8
        self._dma_cfg = [0] * 8
        self.dma_transfers: int = 0

        # RGB WS2812 state (4 LEDs, each (R, G, B))
        self.rgb_leds: List[Tuple[int, int, int]] = [(0, 0, 0)] * 4
        self.rgb_frames: int = 0
        self.pwm5_duty: int = 0

        # Telemetry / speed / live hardware-signal state
        self.total_insns = 0
        self.sim_time_ms = 0
        self.pc = self.fw.reset_vector | 1
        self._delayed_irqs: List[Tuple[int, int, int]] = []  # (due_insns, irq_num, spi2_status_or)
        self._idle_hit: bool = False
        self._idle_hook_va: Optional[int] = None
        self.gpio_idata: Dict[int, int] = {a: 0xFFFFFFFF for a in self.GPIO_IDATA_ADDRS}
        self.adc_channels: Dict[int, int] = {
            0: 2000, 1: 2000,
            2: 2800,  # acc_ad_raw_val (~52.8V battery present -> > 1000 prevents POWER_DOWN!)
            4: 0,     # charge_ad_raw_val (0 = unplugged)
            8: 2600,  # seat_ad_raw_val (seated)
            9: 2400,  # visble_ad_raw_val (ambient light lux)
            10: 2000,
            12: 2400,
        }
        self.live_pwm: Dict[int, int] = {}
        self.live_gpio_out: Dict[int, int] = {}
        self.live_uart_tx: List[Dict[str, object]] = []
        self.live_uart_seq: int = 0
        self.wheel_factor: int = 5478  # Learned live from firmware's car_type table @ 0x24688!
        self._last_written_odo_m: Optional[int] = None

        # Virtual Vehicle Bus (Virtual Motor Controller ECU + Virtual BMS + RTC + BLE)
        # Disabled by default for bare-bench boot tests; enabled in live FreeRTOS interactive mode.
        self.use_virtual_bus: bool = False
        self.virtual_bus: Dict[str, Any] = {
            "ecu_online": True,
            "raw_speed_kmh": 0.0,
            "ride_mode": 2,         # 1, 2, 3
            "gear_parking": False,
            "push_mode": False,
            "cruise": False,
            "regen": False,
            "soc_pct": 90,
            "charging": False,
            "high_temp": False,
            "low_temp": False,
            "malfunction": False,
            "ble_connected": True,
            "odo_km": 3688.0,
            "rtc_hour_utc": 4,
            "rtc_min": 0,
        }

        # Diagnostics
        self.mmio_read_counts: Counter = Counter()
        self.mmio_write_counts: Counter = Counter()
        self.unmapped_events: List[str] = []

        # Initialize all GPIO input pins HIGH (all active-low physical keys released)
        for a, val in self.gpio_idata.items():
            self.uc.mem_write(a, struct.pack("<I", val))

        self._install_peripheral_hooks()
        self._install_rtos_hooks()
        self._reset_cpu()

    @classmethod
    def from_file(cls, path: str | Path, **kwargs) -> "DisEmulator":
        return cls(path, **kwargs)

    @property
    def full_log(self) -> str:
        text = "\n".join(self.log_buffer)
        if self._log_partial:
            text = (text + "\n" + self._log_partial) if text else self._log_partial
        return text

    def _reset_cpu(self) -> None:
        sp = self.fw.initial_sp
        self.uc.reg_write(UC_ARM_REG_SP, sp)
        self.uc.reg_write(UC_ARM_REG_MSP, sp)
        self.uc.reg_write(UC_ARM_REG_PSP, sp)
        self.uc.reg_write(UC_ARM_REG_CONTROL, 0)
        self.pc = self.fw.reset_vector | 1

    def _install_peripheral_hooks(self) -> None:
        self.uc.hook_add(UC_HOOK_MEM_READ, self._hook_periph_read, begin=0x40000000, end=0x400FFFFF)
        self.uc.hook_add(UC_HOOK_MEM_WRITE, self._hook_periph_write, begin=0x40000000, end=0x400FFFFF)
        self.uc.hook_add(UC_HOOK_MEM_READ_UNMAPPED | UC_HOOK_MEM_WRITE_UNMAPPED, self._hook_unmapped)

    def _build_virtual_ecu_frame(self) -> bytes:
        """Build the authentic 31-byte ECU controller CAN telemetry frame for 0x27B10."""
        vb = self.virtual_bus
        park = bool(vb.get("gear_parking", False))
        push = bool(vb.get("push_mode", False))
        cruise = bool(vb.get("cruise", False)) and not park
        raw_kmh = 0.0 if park else max(0.0, float(vb.get("raw_speed_kmh", 0.0)))
        wf = max(100, int(self.wheel_factor or 5478))
        # Reverse of firmware 0x24688: m_per_h = floor(rpm * wheel_factor / 100); ceil ensures exact integer km/h match!
        rpm = 0 if raw_kmh <= 0.0 else max(0, min(30000, int((raw_kmh * 1000.0 * 100.0 + wf - 1) // wf)))
        # Firmware 0x248bc maps byte[0x0E] bits[2:0]: 0->MODE 1, 1->MODE 2, 2->MODE 3
        mode_idx = max(0, min(2, int(vb.get("ride_mode", 2)) - 1))

        buf = bytearray(31)
        # byte[2]: bit5=park, bit7=cruise
        buf[2] = ((1 << 5) if park else 0) | ((1 << 7) if cruise else 0)
        # bytes[4..5]: signed 16-bit motor RPM (parsed by firmware 0x24620 using car_type table 0x200146B0!)
        struct.pack_into("<h", buf, 4, rpm)
        # byte[0x0A]: bit4=push/walk mode (5 km/h cap in firmware 0x19B54!)
        buf[0x0A] = (1 << 4) if push else 0
        # byte[0x0D]: bit0=park mode glyph
        buf[0x0D] = 1 if park else 0
        # byte[0x0E]: bits[2:0]=ride mode; byte[0x0F]: bit3=mode_valid
        buf[0x0E] = mode_idx
        buf[0x0F] = (1 << 3)
        return bytes(buf)

    _RTOS_PROFILES: Dict[str, Dict[str, Any]] = {
        "Release-Mzmix_VCU": {
            "idle_hook": 0x0004C584,
            "mid_adc_read": 0x00011B70,
            "wheel_factor": 0x00024688,
            "get_ecu_rx_frame": 0x00027B10,
            "is_ecu_online": 0x00027B4C,
            "nb_get_param": 0x0003F7B0,
            "rtc_hour_pid": 0x02885101,
            "rtc_min_pid": 0x02905201,
            "ble_get_state": 0x00036114,
            "pwm_set_duty": 0x0003F8FC,
            "rgb_ch": (0x02184301, 0x01F83F01, 0x01F03E01),
            "gpio_write": 0x00011758,
            "uart_tx_frame": 0x0003C298,
            "seglcd_ram": 0x2000CDF4,
            "soc_va": 0x20000434,
            "bms_base": 0x20008AE4,
            "odo_m_va": 0x20015B3A,
            "ecu_hb_va": 0x20015A32,  # 0x20015A20 + 0x12: ECU heartbeat flag (prevents 8m+2m=10m fault lamp!)
            "imu_stubs": (0x0003DDD4, 0x0003DE0C, 0x0003DE30, 0x0003DE54),  # Virtual IMU boundary (init/drdy/raw/phys)
        },
        "Release-24D03VCU_VCU": {
            "idle_hook": 0x0004C050,
            "mid_adc_read": 0x00011B70,
            "wheel_factor": 0x00024774,
            "get_ecu_rx_frame": 0x00027B90,
            "is_ecu_online": 0x00027BCC,
            "nb_get_param": 0x0003F260,
            "rtc_hour_pid": 0x02A85501,
            "rtc_min_pid": 0x02B05601,
            "ble_get_state": 0x00035B60,
            "pwm_set_duty": 0x0003F3AC,
            "rgb_ch": (0x02384701, 0x02184301, 0x02104201),
            "gpio_write": 0x00011758,
            "uart_tx_frame": 0x0003BB48,
            "seglcd_ram": 0x2000B15C,
            "soc_va": 0x2000033D,
            "bms_base": 0x20006E2C,
            "odo_m_va": 0x20013702,
        },
    }

    def _get_rtos_profile(self) -> Optional[Dict[str, Any]]:
        for key, cfg in self._RTOS_PROFILES.items():
            if key in self.fw.version_string:
                return cfg
        return None

    def sync_virtual_bus_sram(self) -> None:
        """Sync virtual BMS/nvdata signals into the running MZMIX2024/FZ1_60 FreeRTOS before stepping."""
        cfg = self._get_rtos_profile()
        if not self.use_virtual_bus or cfg is None:
            return
        vb = self.virtual_bus
        soc = max(0, min(100, int(round(vb.get("soc_pct", 90)))))
        bms = cfg["bms_base"]
        # Battery SOC byte -> writes bms[0x03] & auto LowBat RED LED (<=19%)!
        self.uc.mem_write(cfg["soc_va"], bytes([soc]))
        # bms[0x04] charging, bms[0x15] recycle inhibit (0=allow), bms[0x1d] high_temp, bms[0x1e] low_temp, bms[0x26] fault
        self.uc.mem_write(bms + 0x04, b"\x01" if vb.get("charging") else b"\x00")
        self.uc.mem_write(bms + 0x15, b"\x00" if vb.get("regen") else b"\x01")
        self.uc.mem_write(bms + 0x1D, b"\x01" if vb.get("high_temp") else b"\x00")
        self.uc.mem_write(bms + 0x1E, b"\x01" if vb.get("low_temp") else b"\x00")
        self.uc.mem_write(bms + 0x26, b"\x01" if vb.get("malfunction") else b"\x00")
        # Feed ECU heartbeat-received flag so 0x037BD2 renews its 8min+2min=10min watchdog deadline
        ecu_hb_va = cfg.get("ecu_hb_va")
        if ecu_hb_va and vb.get("ecu_online", True):
            self.uc.mem_write(ecu_hb_va, b"\x01")
        # nvdata param 0x29 (ODO in meters):
        # Write ONLY when odo_km changes so we never fight the firmware's own odometer / SPI nvdata saver!
        odo_m = max(0, int(round(float(vb.get("odo_km", 3688.0)) * 1000.0)))
        if self._last_written_odo_m != odo_m:
            self._last_written_odo_m = odo_m
            self.uc.mem_write(cfg["odo_m_va"], struct.pack("<I", odo_m))

    def _install_rtos_hooks(self) -> None:
        """Install lightweight hardware-boundary hooks (idle-skip, virtual ADC/ECU/RTC/BLE, native PWM/GPIO/UART observers)."""
        from unicorn import UC_HOOK_CODE
        from unicorn.arm_const import UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2

        cfg = self._get_rtos_profile()
        if cfg is None:
            return
        idle_va = cfg["idle_hook"]
        adc_va = cfg["mid_adc_read"]
        wf_va = cfg["wheel_factor"]
        ecu_rx_va = cfg["get_ecu_rx_frame"]
        ecu_on_va = cfg["is_ecu_online"]
        nb_get_va = cfg["nb_get_param"]
        rtc_h_pid = cfg["rtc_hour_pid"]
        rtc_m_pid = cfg["rtc_min_pid"]
        ble_va = cfg["ble_get_state"]
        pwm_va = cfg["pwm_set_duty"]
        ch_r, ch_g, ch_b = cfg["rgb_ch"]
        gpio_va = cfg["gpio_write"]
        uart_va = cfg["uart_tx_frame"]
        imu_stubs = set(cfg.get("imu_stubs", ()))
        self._idle_hook_va = idle_va

        def on_code(u: Uc, addr: int, sz: int, ud) -> None:
            if addr == idle_va:
                # CPU entered FreeRTOS IDLE task -> fast-forward directly to next 1ms SysTick!
                self._idle_hit = True
                u.emu_stop()
            elif addr == adc_va:  # mid_adc_read(ch)
                ch = u.reg_read(UC_ARM_REG_R0)
                u.reg_write(UC_ARM_REG_R0, self.adc_channels.get(ch, 2000))
                u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))
            elif addr in imu_stubs:  # Virtual IMU boundary (init/drdy/raw/phys -> clean 0, zero RTT spam)
                u.reg_write(UC_ARM_REG_R0, 0)
                u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))
            elif addr == wf_va:  # Learn exact car_type wheel_factor computed by firmware!
                wf = u.reg_read(UC_ARM_REG_R2)
                if 100 < wf < 50000:
                    self.wheel_factor = wf
            elif addr == ecu_rx_va and self.use_virtual_bus:  # get_ecu_rx_frame(dst_ptr)
                dst = u.reg_read(UC_ARM_REG_R0)
                if 0x20000000 <= dst < 0x20040000:
                    u.mem_write(dst, self._build_virtual_ecu_frame())
                u.reg_write(UC_ARM_REG_R0, 31)
                u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))
            elif addr == ecu_on_va and self.use_virtual_bus:  # is_ecu_online()
                u.reg_write(UC_ARM_REG_R0, 1 if self.virtual_bus.get("ecu_online", True) else 0)
                u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))
            elif addr == nb_get_va and self.use_virtual_bus:  # nb_get_param(RTC hour/min)
                pid = u.reg_read(UC_ARM_REG_R0)
                if pid == rtc_h_pid:  # RTC UTC hour (firmware adds +8 timezone!)
                    u.reg_write(UC_ARM_REG_R0, int(self.virtual_bus.get("rtc_hour_utc", 4)) % 24)
                    u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))
                elif pid == rtc_m_pid:  # RTC minute
                    u.reg_write(UC_ARM_REG_R0, int(self.virtual_bus.get("rtc_min", 0)) % 60)
                    u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))
            elif addr == ble_va and self.use_virtual_bus:  # ble_get_state(2) -> BLE LED GPIO 0x40A
                if u.reg_read(UC_ARM_REG_R0) == 2:
                    u.reg_write(UC_ARM_REG_R0, 1 if self.virtual_bus.get("ble_connected", True) else 0)
                    u.reg_write(UC_ARM_REG_PC, u.reg_read(UC_ARM_REG_LR))
            elif addr == pwm_va:  # nb_set_param / pwm_set_duty(ch, val)
                ch = u.reg_read(UC_ARM_REG_R0)
                val = u.reg_read(UC_ARM_REG_R1) & 0xFF
                self.live_pwm[ch] = val
                if ch in (ch_r, ch_g, ch_b):
                    r = self.live_pwm.get(ch_r, 0)
                    g = self.live_pwm.get(ch_g, 0)
                    b = self.live_pwm.get(ch_b, 0)
                    self.rgb_leds = [(r, g, b)] * 4
                    self.rgb_frames += 1
            elif addr == gpio_va:  # gpio_write(pin, val)
                pin = u.reg_read(UC_ARM_REG_R0) & 0xFFFF
                val = u.reg_read(UC_ARM_REG_R1) & 0xFF
                self.live_gpio_out[pin] = val
            elif addr == uart_va:  # uart_tx_frame(msg_ptr)
                r0 = u.reg_read(UC_ARM_REG_R0)
                if 0x20000000 <= r0 < 0x20040000:
                    hdr = bytes(u.mem_read(r0, 16))
                    _, ch, rlen, rsrc, rdst, rcmd, _, ridx, _, rptr = struct.unpack("<BBHBBBBHHI", hdr)
                    if rdst == 0x23:
                        rpay = (
                            bytes(u.mem_read(rptr, min(rlen, 32)))
                            if (rlen > 0 and 0x20000000 <= rptr < 0x20040000)
                            else b""
                        )
                        self.live_uart_seq += 1
                        self.live_uart_tx.append({
                            "seq": self.live_uart_seq,
                            "t_ms": self.sim_time_ms,
                            "src": rsrc,
                            "dst": rdst,
                            "cmd": rcmd,
                            "idx": ridx & 0xFF,
                            "payload_hex": rpay.hex().upper(),
                        })
                        if len(self.live_uart_tx) > 128:
                            self.live_uart_tx = self.live_uart_tx[-128:]

        hook_vas = [
            idle_va, adc_va, wf_va, ecu_rx_va, ecu_on_va,
            nb_get_va, ble_va, pwm_va, gpio_va, uart_va,
            *imu_stubs,
        ]
        for hook_va in hook_vas:
            self.uc.hook_add(UC_HOOK_CODE, on_code, begin=hook_va, end=hook_va)

    def read_live_seglcd_ram(self) -> Optional[bytes]:
        """Read the raw 20-byte /dev/i2c0 @ 0x38 hardware Segment LCD RAM straight from live FreeRTOS SRAM."""
        cfg = self._get_rtos_profile()
        if cfg is not None:
            return bytes(self.uc.mem_read(cfg["seglcd_ram"], 20))
        if "Release-D3X_VCU" in self.fw.version_string:
            return bytes(self.uc.mem_read(0x2000B0B4, 20))
        return None

    def set_gpio_pin(self, pin_id: int, level: int) -> None:
        """Drive a physical ACM32F403 GPIO input pin (e.g. 0x0302 = GPIOD[2]) HIGH(1) or LOW(0)."""
        port = (pin_id >> 8) & 0xFF
        bit = pin_id & 0xFF
        reg_addr = 0x4001F000 + (port // 2) * 0x400 + 0x14
        shift = bit + (16 if (port % 2) else 0)
        cur = self.gpio_idata.get(reg_addr, 0xFFFFFFFF)
        cur = (cur | (1 << shift)) if level else (cur & ~(1 << shift))
        self.gpio_idata[reg_addr] = cur & 0xFFFFFFFF
        self.uc.mem_write(reg_addr, struct.pack("<I", self.gpio_idata[reg_addr]))

    def _hook_unmapped(self, uc: Uc, access: int, address: int, size: int, value: int, user_data) -> bool:
        pc = uc.reg_read(UC_ARM_REG_PC)
        msg = f"UNMAPPED access={access} @{address:#010x} sz={size} val={value:#x} PC={pc:#010x}"
        self.unmapped_events.append(msg)
        if self.trace_mmio:
            print(f"  [{msg}]")
        return False

    def _hook_periph_write(self, uc: Uc, access: int, address: int, size: int, value: int, user_data) -> None:
        if self.trace_mmio:
            pc = uc.reg_read(UC_ARM_REG_PC)
            self.mmio_write_counts[(address, pc)] += 1
            if self.mmio_write_counts[(address, pc)] <= 2:
                print(f"  [W] @{address:#010x} = {value:#010x} PC={pc:#010x}")

        # ACM32F403 GPIOAB ODATA (0x4001F010): bit 15 (0x8000) is SPI2 Flash CS (active-low)
        if address == 0x4001F010:
            if value & 0x8000:
                self.spi_flash.cs_deassert()
                self._spi2_rx_fifo.clear()
            else:
                self.spi_flash.cs_assert()
                self._spi2_rx_fifo.clear()
        # ACM32F403 SPI2 (0x40020800): external SPI Flash
        elif address == SPI2_BASE + 0x00:  # DAT (TX byte)
            rx = self.spi_flash.transfer_byte(value & 0xFF)
            self._spi2_rx_fifo.append(rx)
        elif address == SPI2_BASE + 0x20:  # FIFO clear
            if value & 0x01:
                self._spi2_rx_fifo.clear()
        elif address == SPI2_BASE + 0x24:  # STATUS clear
            self._spi2_status &= ~value
            if value & 0x02:
                self._spi2_status = 0
        # ACM32F403 DMA (0x40021000)
        elif address == DMA_BASE + 0x0C:  # INT_TC_CLR
            self._dma_tc_status &= ~value
            uc.mem_write(DMA_BASE + 0x04, struct.pack("<I", self._dma_tc_status))
        elif DMA_BASE + 0x100 <= address < DMA_BASE + 0x200:
            ch = (address - (DMA_BASE + 0x100)) // 0x20
            reg = (address - (DMA_BASE + 0x100)) % 0x20
            if reg == 0x00:
                self._dma_saddr[ch] = value
            elif reg == 0x04:
                self._dma_daddr[ch] = value
            elif reg == 0x0C:
                self._dma_ctrl[ch] = value
            elif reg == 0x10:
                old_en = bool(self._dma_cfg[ch] & 0x01)
                self._dma_cfg[ch] = value & ~0x01
                if (value & 0x01) and not old_en:  # 0->1 rising edge on CH_EN
                    self._execute_dma_channel(ch)

    def _execute_dma_channel(self, ch: int) -> None:
        saddr = self._dma_saddr[ch]
        daddr = self._dma_daddr[ch]
        ctrl = self._dma_ctrl[ch]
        count = ctrl & 0xFFF
        src_inc = bool(ctrl & (1 << 26))
        dst_inc = bool(ctrl & (1 << 27))
        src_w = 1 << ((ctrl >> 18) & 3)
        dst_w = 1 << ((ctrl >> 21) & 3)
        self.dma_transfers += 1

        if count > 0:
            if daddr == SPI2_BASE:  # Memory -> SPI2 TX
                for i in range(count):
                    addr = saddr + (i * src_w if src_inc else 0)
                    b = self.uc.mem_read(addr, 1)[0]
                    rx = self.spi_flash.transfer_byte(b)
                    self._spi2_rx_fifo.append(rx)
            elif saddr == SPI2_BASE:  # SPI2 RX -> Memory
                buf = bytearray(count)
                for i in range(count):
                    if self._spi2_rx_fifo:
                        buf[i] = self._spi2_rx_fifo.pop(0)
                    else:
                        buf[i] = self.spi_flash.transfer_byte(0xFF)
                if dst_inc:
                    self.uc.mem_write(daddr, bytes(buf))
                else:
                    self.uc.mem_write(daddr, bytes([buf[-1]]))
            elif (daddr & 0xFFFF0000) in (0x40000000, 0x40010000) and count == 96 and src_w == 2:
                # PWM0 WS2812 DMA (96 half-words = 12 bytes = 4 GRB/RGB LEDs)
                raw = bytes(self.uc.mem_read(saddr, 192))
                samples = struct.unpack("<96H", raw)
                self._decode_ws2812(samples)
            elif 0x20000000 <= saddr < 0x20040000 and 0x20000000 <= daddr < 0x20040000:
                data = bytes(self.uc.mem_read(saddr, count * src_w))
                self.uc.mem_write(daddr, data)

        # Mark TC and schedule DMA/SPI2 IRQ after realistic transfer latency (~600 insns)
        # so the caller always finishes HAL_SPI_Enable_DMA() + xSemaphoreTake() first!
        self._dma_tc_status |= (1 << ch)
        self.uc.mem_write(DMA_BASE + 0x04, struct.pack("<I", self._dma_tc_status))
        self.uc.mem_write(DMA_BASE + 0x100 + ch * 0x20 + 0x10, struct.pack("<I", self._dma_cfg[ch] & ~1))
        due = self.total_insns + 500
        if ctrl & (1 << 31):  # ITC_EN
            self._delayed_irqs.append((due, 9, 0))
        if daddr == SPI2_BASE:
            self._delayed_irqs.append((due + 100, 30, 0x4002))  # BATCH_DONE | TX_BATCH_DONE
        elif saddr == SPI2_BASE:
            self._delayed_irqs.append((due + 100, 30, 0x8002))  # BATCH_DONE | RX_BATCH_DONE

    def _decode_ws2812(self, samples: Tuple[int, ...]) -> None:
        """Decode 96 PWM duty samples (high ~0xAE14 = 1, low ~0x51EB = 0) into 4 RGB LEDs (GRB order)."""
        bs = bytearray(12)
        for bit_idx, val in enumerate(samples):
            if val > 0x8000:
                bs[bit_idx // 8] |= 1 << (7 - (bit_idx % 8))
        leds = []
        for i in range(4):
            g, r, b = bs[i * 3], bs[i * 3 + 1], bs[i * 3 + 2]
            leds.append((r, g, b))
        self.rgb_leds = leds
        self.rgb_frames += 1

    def _hook_periph_read(self, uc: Uc, access: int, address: int, size: int, value: int, user_data) -> None:
        if address in self.gpio_idata:
            uc.mem_write(address, struct.pack("<I", self.gpio_idata[address]))
        elif address in self.SCU_READ_OR:
            cur = struct.unpack("<I", uc.mem_read(address, 4))[0]
            uc.mem_write(address, struct.pack("<I", cur | self.SCU_READ_OR[address]))
        elif address == DMA_BASE + 0x04:  # DMA INT_TC_STATUS
            uc.mem_write(address, struct.pack("<I", self._dma_tc_status))
        elif DMA_BASE + 0x100 <= address < DMA_BASE + 0x200 and ((address - (DMA_BASE + 0x100)) % 0x20) == 0x10:
            ch = (address - (DMA_BASE + 0x100)) // 0x20
            uc.mem_write(address, struct.pack("<I", self._dma_cfg[ch]))
        elif address == SPI2_BASE + 0x00:  # SPI2 DAT (RX)
            b = self._spi2_rx_fifo.pop(0) if self._spi2_rx_fifo else 0xFF
            uc.mem_write(address, struct.pack("<I", b))
        elif address == SPI2_BASE + 0x18:  # SPI2 STATUS: bit0=TX_BUSY(0=idle), bit1=BATCH_DONE, bit14=TX, bit15=RX
            uc.mem_write(address, struct.pack("<I", self._spi2_status))
        elif (address & 0xFFFFF000) in (0x40013000, 0x40020000):
            # Generic SPI1/SPI3 STATUS: bit0=TX_BUSY(0=idle)
            off = address & 0xFF
            if off == 0x18:
                uc.mem_write(address, struct.pack("<I", 0x00))
        elif (address & 0xFFFFFC00) in (0x40013800, 0x40004400, 0x40004800, 0x40004C00):
            # ACM32F403 UART FR (offset 0x18): bit 7 = TXFE (TX FIFO empty), bit 4 = RXFE (RX FIFO empty)
            off = address & 0xFF
            if off == 0x18:
                uc.mem_write(address, struct.pack("<I", 0x90))

        if self.trace_mmio:
            pc = uc.reg_read(UC_ARM_REG_PC)
            self.mmio_read_counts[(address, pc)] += 1
            if self.mmio_read_counts[(address, pc)] == 1:
                cur = struct.unpack("<I", uc.mem_read(address & ~3, 4))[0]
                print(f"  [R] @{address:#010x} -> {cur:#010x} PC={pc:#010x}")

    def _drain_rtt(self) -> str:
        raw = self.rtt.read_up(0)
        if not raw:
            return ""
        text = raw.decode("utf-8", errors="replace")
        self._log_partial += text
        while "\n" in self._log_partial:
            line, self._log_partial = self._log_partial.split("\n", 1)
            line = line.rstrip("\r")
            self.log_buffer.append(line)
            if self.on_log:
                self.on_log(line)
        return text

    def send_console(self, cmd: str) -> int:
        """Send a command string into the firmware's RTT console (e.g., 'help\\n')."""
        if not cmd.endswith("\n"):
            cmd += "\n"
        return self.rtt.write_down(cmd.encode("utf-8"), 0)

    def step_ms(self, ms: int = 1, insns_per_ms: int = 15000) -> str:
        """Advance emulation by `ms` simulated milliseconds (triggering 1ms SysTick each)."""
        collected = []
        for _ in range(ms):
            remaining = insns_per_ms
            while remaining > 0 and not self.core.reset_requested:
                # Promote any due delayed peripheral IRQs (one SPI2 IRQ at a time)
                if self._delayed_irqs:
                    still = []
                    spi2_promoted = False
                    for due, irq_num, spi_st in self._delayed_irqs:
                        if self.total_insns >= due:
                            if irq_num == 30:
                                if spi2_promoted or (30 in self.core.pending_irqs):
                                    still.append((due + 200, irq_num, spi_st))
                                    continue
                                self._spi2_status |= spi_st
                                spi2_promoted = True
                            self.core.raise_irq(irq_num)
                        else:
                            still.append((due, irq_num, spi_st))
                    self._delayed_irqs = still

                # Deliver pending exceptions before running next slice
                self.pc = self.core.service_pending(self.pc)
                # When PendSV is pending inside a FreeRTOS critical section (BASEPRI=0x40),
                # single-step (~5 insns) so PendSV fires IMMEDIATELY on the exact instruction
                # that lowers BASEPRI back to 0 (matching Cortex-M hardware!).
                if self.core.pending_pendsv and not self.core.in_handler:
                    chunk = 1
                elif (self.core.pending_systick or self.core.pending_irqs) and not self.core.in_handler:
                    chunk = min(remaining, 8)
                else:
                    chunk = min(remaining, 400 if self._delayed_irqs else 2500)
                start_pc = self.pc
                self._idle_hit = False
                try:
                    self.uc.emu_start(start_pc, 0, count=chunk)
                except Exception as exc:
                    cur_pc = self.uc.reg_read(UC_ARM_REG_PC)
                    raise RuntimeError(
                        f"DIS emulation fault at PC={cur_pc:#010x} (started {start_pc:#010x}, "
                        f"in_handler={self.core.in_handler}, active_vec={self.core.active_vec}): {exc}"
                    ) from exc

                if self.core.next_pc is not None:
                    self.pc = self.core.next_pc
                    self.core.next_pc = None
                    # Approximate small instruction cost on exception transition
                    remaining -= 200
                    self.total_insns += 200
                elif self._idle_hit and not self._delayed_irqs:
                    # FreeRTOS IDLE task reached -> fast-forward straight to next 1ms SysTick!
                    self.pc = self.uc.reg_read(UC_ARM_REG_PC) | 1
                    self.total_insns += 200
                    break
                else:
                    self.pc = self.uc.reg_read(UC_ARM_REG_PC) | 1
                    remaining -= chunk
                    self.total_insns += chunk

            # Fire 1ms SysTick
            self.sim_time_ms += 1
            self.core.trigger_systick()
            out = self._drain_rtt()
            if out:
                collected.append(out)
        return "".join(collected)
