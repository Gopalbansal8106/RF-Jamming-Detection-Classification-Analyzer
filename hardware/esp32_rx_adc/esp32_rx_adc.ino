/*
 * ESP32 #2: Real-Time 12-bit ADC Frame Sampler (Hardware-in-the-Loop RX)
 * Samples GPIO 34 (ADC1_CH6) at 20,000 Hz for N = 1024 samples per frame,
 * then streams a CSV line to Python over USB Serial at 921600 baud:
 *   FRAME,20000,<s0>,<s1>,...,<s1023>
 */

#include <Arduino.h>

#define ADC_PIN 34
#define FS_HZ 20000
#define SAMPLE_PERIOD_US 50
#define FRAME_LEN 1024

uint16_t buf[FRAME_LEN];

void setup() {
  Serial.begin(921600);
  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);  // Full 0 - 3.3V input range
  delay(200);
}

void loop() {
  uint32_t nextUs = micros();
  for (int i = 0; i < FRAME_LEN; i++) {
    while ((int32_t)(micros() - nextUs) < 0) {
      // Wait for exact 50 us sample tick
    }
    nextUs += SAMPLE_PERIOD_US;
    buf[i] = (uint16_t)analogRead(ADC_PIN);
  }

  Serial.print("FRAME,");
  Serial.print(FS_HZ);
  for (int i = 0; i < FRAME_LEN; i++) {
    Serial.print(',');
    Serial.print(buf[i]);
  }
  Serial.println();
  delay(80);  // Brief pause between frames
}
