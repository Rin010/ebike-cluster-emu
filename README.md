# EV Cluster PC Firmware Emulator

PC-side real-ARM firmware emulator for dual-MCU electric bicycle instrument clusters (**ACM32F403 Cortex-M33 DIS** + **BES2600 Cortex-M33 TFT**) powered by [Unicorn Engine](https://www.unicorn-engine.org/) and FastAPI + WebSocket.

> **备注**：因无控制器（ECU）固件，部分控制器联动功能（油门动力输出、边撑/坐垫联动、巡航、倒车、电量电压模拟等）为虚拟总线模拟实现，可能与真机存在差异。

## 特性

- **真实 ACM32F403 FreeRTOS 实时硬件闭环**：从 `Reset_Handler` 启动真实 ARM Cortex-M33 固件，驱动 1ms SysTick / PendSV / SPI Flash / RTT 控制台、20 字节 `/dev/i2c0 @ 0x38` 硬件断码屏显存、3 通道 PWM RGB 氛围灯条、全部指示灯 PWM 与 UART 串口通信。
- **真实 BES2600 LVGL 8.x 全彩屏渲染**：在 Unicorn 中直接执行真实 TFT 固件 LVGL 引擎，输出原生 `240×320 RGB565` 帧缓冲，支持原生设置菜单与 `DIS ↔ TFT` 双向串口协议。
- **零去抖 WebSocket (`/ws/io`) 原始按键直通**：前端所有物理按键直接将原始按下/松开电平经 WebSocket 送入固件 GPIO 输入寄存器，由固件自身完成去抖、单击/双击/三击与长按识别。
- **固件热加载**：支持将自有 `.bin` 固件放入 `./assets/` 目录、通过环境变量 `EMU_ASSETS_DIR` 指定目录，或在 Web 页面直接上传加载（本仓库不包含任何固件文件）。

## 快速开始

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

将您的 DIS / TFT 固件 `.bin` 文件放入 `./assets/` 目录（或设置 `EMU_ASSETS_DIR=/path/to/assets`），然后启动 Web 模拟器：

```bash
python cli.py web --port 8765
```

浏览器打开 `http://127.0.0.1:8765/` 即可使用。

## 运行测试

```bash
pytest -v
```

> 若未放置本地固件资产，依赖固件的测试用例会自动跳过，基础加密与 WebSocket 测试仍会执行。

## 致谢与参考

- 固件调试工具与相关研究参考：[https://github.com/EVWD1337/NinebotDebug](https://github.com/EVWD1337/NinebotDebug)

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。本仓库不包含任何第三方固件文件，仅供学习与嵌入式开发调试使用。
