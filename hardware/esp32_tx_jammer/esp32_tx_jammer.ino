/*
 * ESP32 #1: Low-IF Signal + Jammer DAC Synthesizer (Hardware-in-the-Loop TX)
 * Outputs on GPIO 25 (DAC1) centered at ~1.65V (mid-scale 128).
 * Sample rate: 20,000 Hz (50 us period).
 * Press BOOT button (GPIO 0) or send '0'-'7' over Serial Monitor to switch mode:
 *   0: Clean (BPSK low-IF signal @ 3.5 kHz)
 *   1: Barrage Broadband Noise
 *   2: Partial-Band Noise (simple 1st-order IIR around 5.5 kHz)
 *   3: Single-Tone CW (6.2 kHz)
 *   4: Multi-Tone Comb (2.2 kHz, 5.1 kHz, 7.6 kHz)
 *   5: Sweep / Linear Chirp (1.5 kHz -> 8.5 kHz)
 *   6: Pulsed Burst (25% duty cycle)
 *   7: Modulated BPSK Interferer (@ 6.0 kHz)
 */

#include <Arduino.h>
#include <math.h>

#define DAC_PIN 25
#define BTN_PIN 0
#define FS_HZ 20000
#define SAMPLE_PERIOD_US 50
#define LUT_SIZE 256

volatile uint8_t currentMode = 0;
uint8_t sinLut[LUT_SIZE];

uint32_t lfsr = 0xACE1u;
float phaseHost = 0.0f;
float phaseJ1 = 0.0f, phaseJ2 = 0.0f, phaseJ3 = 0.0f;
float chirpFreq = 1500.0f;
uint32_t sampleCount = 0;
float lpStateI = 0.0f;
int8_t hostSym = 1;
int8_t jamSym = 1;

inline float fastRandSigned() {
  uint32_t bit = ((lfsr >> 0) ^ (lfsr >> 2) ^ (lfsr >> 3) ^ (lfsr >> 5)) & 1u;
  lfsr = (lfsr >> 1) | (bit << 15);
  return ((float)(lfsr & 0xFF) / 127.5f) - 1.0f;
}

inline float lutSin(float phaseRad) {
  float norm = phaseRad / (2.0f * PI);
  norm -= floorf(norm);
  int idx = ((int)(norm * LUT_SIZE)) & (LUT_SIZE - 1);
  return ((float)sinLut[idx] - 127.5f) / 127.5f;
}

void printMode() {
  const char* names[] = {
    "0: Clean", "1: Barrage", "2: Partial-Band", "3: Single-Tone",
    "4: Multi-Tone", "5: Sweep (Chirp)", "6: Pulsed", "7: Modulated BPSK"
  };
  Serial.print("TX Mode -> ");
  Serial.println(names[currentMode]);
}

void setup() {
  Serial.begin(115200);
  pinMode(BTN_PIN, INPUT_PULLUP);
  for (int i = 0; i < LUT_SIZE; i++) {
    sinLut[i] = (uint8_t)roundf(127.5f + 127.5f * sinf(2.0f * PI * i / LUT_SIZE));
  }
  printMode();
}

void loop() {
  static uint32_t nextUs = micros();
  static bool lastBtn = HIGH;
  static uint32_t lastDebounce = 0;

  // Handle Serial mode selection
  if (Serial.available()) {
    char c = Serial.read();
    if (c >= '0' && c <= '7') {
      currentMode = (uint8_t)(c - '0');
      printMode();
    }
  }

  // Handle BOOT button cycling
  bool btn = digitalRead(BTN_PIN);
  if (lastBtn == HIGH && btn == LOW && (millis() - lastDebounce) > 250) {
    currentMode = (currentMode + 1) % 8;
    lastDebounce = millis();
    printMode();
  }
  lastBtn = btn;

  // Fixed-rate 20 kHz synthesis
  uint32_t now = micros();
  if ((int32_t)(now - nextUs) < 0) return;
  nextUs += SAMPLE_PERIOD_US;
  sampleCount++;

  // Update host BPSK symbol every 20 samples (1000 baud @ 3.5 kHz IF)
  if ((sampleCount % 20) == 0) {
    hostSym = (fastRandSigned() >= 0.0f) ? 1 : -1;
  }
  phaseHost += 2.0f * PI * 3500.0f / FS_HZ;
  if (phaseHost > 2.0f * PI) phaseHost -= 2.0f * PI;
  float sig = 0.28f * hostSym * lutSin(phaseHost);

  float jam = 0.0f;
  switch (currentMode) {
    case 0:  // Clean + tiny DAC/channel noise
      jam = 0.04f * fastRandSigned();
      break;
    case 1:  // Barrage wideband noise
      jam = 0.60f * fastRandSigned();
      break;
    case 2: {  // Partial-band low-pass noise modulated to 6.5 kHz
      float n = fastRandSigned();
      lpStateI = 0.85f * lpStateI + 0.15f * n;
      phaseJ1 += 2.0f * PI * 6500.0f / FS_HZ;
      if (phaseJ1 > 2.0f * PI) phaseJ1 -= 2.0f * PI;
      jam = 1.10f * lpStateI * lutSin(phaseJ1);
      break;
    }
    case 3:  // Single-Tone CW @ 6.2 kHz
      phaseJ1 += 2.0f * PI * 6200.0f / FS_HZ;
      if (phaseJ1 > 2.0f * PI) phaseJ1 -= 2.0f * PI;
      jam = 0.62f * lutSin(phaseJ1);
      break;
    case 4:  // Multi-Tone Comb
      phaseJ1 += 2.0f * PI * 2200.0f / FS_HZ;
      phaseJ2 += 2.0f * PI * 5400.0f / FS_HZ;
      phaseJ3 += 2.0f * PI * 7600.0f / FS_HZ;
      if (phaseJ1 > 2.0f * PI) phaseJ1 -= 2.0f * PI;
      if (phaseJ2 > 2.0f * PI) phaseJ2 -= 2.0f * PI;
      if (phaseJ3 > 2.0f * PI) phaseJ3 -= 2.0f * PI;
      jam = 0.25f * (lutSin(phaseJ1) + lutSin(phaseJ2) + lutSin(phaseJ3));
      break;
    case 5:  // Linear Sweep 1.2 kHz -> 8.5 kHz every 50 ms
      chirpFreq += 7.3f;
      if (chirpFreq > 8500.0f) chirpFreq = 1200.0f;
      phaseJ1 += 2.0f * PI * chirpFreq / FS_HZ;
      if (phaseJ1 > 2.0f * PI) phaseJ1 -= 2.0f * PI;
      jam = 0.62f * lutSin(phaseJ1);
      break;
    case 6:  // Pulsed burst (25% duty cycle over 400-sample period)
      if ((sampleCount % 400) < 100) {
        jam = 0.68f * fastRandSigned();
      }
      break;
    case 7:  // Modulated BPSK jammer (1250 baud @ 6.0 kHz)
      if ((sampleCount % 16) == 0) {
        jamSym = (fastRandSigned() >= 0.0f) ? 1 : -1;
      }
      phaseJ1 += 2.0f * PI * 6000.0f / FS_HZ;
      if (phaseJ1 > 2.0f * PI) phaseJ1 -= 2.0f * PI;
      jam = 0.58f * jamSym * lutSin(phaseJ1);
      break;
  }

  float out = 128.0f + 115.0f * (sig + jam);
  if (out < 0.0f) out = 0.0f;
  if (out > 255.0f) out = 255.0f;
  dacWrite(DAC_PIN, (uint8_t)out);
}
