# ESP32 Hardware-in-the-Loop (HIL) Setup & Wiring Guide

This optional hardware extension lets you demonstrate **real analog signal capture, quantization noise, and live jamming classification** using 1 or 2 standard ESP32 boards (~₹400 each), without transmitting illegal RF jamming.

---

## Option 1: Dual-ESP32 Setup (Recommended for Live Demo)
- **ESP32 #1 (`esp32_tx_jammer.ino`)**: Synthesizes a 3.5 kHz low-IF BPSK communication signal + selectable jammer (`0`–`7`) on **DAC1 (`GPIO 25`)** at $f_s = 20\text{ kHz}$.
- **ESP32 #2 (`esp32_rx_adc.ino`)**: Samples the analog signal on **ADC1 (`GPIO 34`)** at $20\text{ kHz}$ (12-bit resolution) and streams frames over USB UART (`921600` baud) to the Python analyzer.

### Simple RC Reconstruction Filter + Breadboard Wiring
```text
ESP32 #1 (TX)                                  ESP32 #2 (RX)
  GPIO 25 (DAC1) ──[ 1 kΩ ]──┬──[ 470 Ω ]──► GPIO 34 (ADC1_CH6)
                             │
                          [ 10 nF ]  (fc ≈ 15.9 kHz anti-imaging LPF)
                             │
  GND ───────────────────────┴─────────────── GND
```
- **Why the RC filter matters (great viva point!):** The ESP32 DAC outputs a zero-order-hold staircase waveform. A `1 kΩ + 10 nF` low-pass filter ($f_c = \frac{1}{2\pi R C} \approx 15.9\text{ kHz}$) smooths out DAC step images above Nyquist ($f_s/2 = 10\text{ kHz}$) before ADC sampling.
- **Common Ground:** Always connect `GND` of ESP32 #1 to `GND` of ESP32 #2.

---

## Option 2: Single-ESP32 Loopback Test
If you only have **one** ESP32, you can merge the DAC timer/loop or use two pins on the same ESP32 (`GPIO 25` → RC filter → `GPIO 34`), though two separate ESP32s give clean independent clock domains (demonstrating real clock-drift resilience!).

---

## Flashing & Running
1. Open `hardware/esp32_tx_jammer/esp32_tx_jammer.ino` in Arduino IDE, select **ESP32 Dev Module**, and upload to ESP32 #1.
2. Open `hardware/esp32_rx_adc/esp32_rx_adc.ino` and upload to ESP32 #2.
3. Keep ESP32 #2 plugged into your PC USB port (note its `COMx` port).
4. Launch the Python dashboard:
   ```bash
   python main.py demo
   ```
5. Switch the UI to **Live ESP32 Serial**, select the `COM` port of ESP32 #2, and press the **BOOT button** on ESP32 #1 to cycle through all 8 jamming modes live!
