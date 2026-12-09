# Detection and Classification of RF Jamming Using Signal Processing & Statistical Analysis

A 5th-semester ECE Project-Based Learning (PBL) system that detects and classifies **8 RF signal states (Clean + 7 Jamming Techniques)** across **QPSK**, **OFDM**, and **DSSS** communication links—combining classical DSP, statistical hypothesis testing, higher-order cumulants, cyclostationary analysis, and optional **ESP32 Hardware-in-the-Loop (HIL)** acquisition.

---

## 1. Jamming Taxonomy (8 Classes)
| ID | Class | Signal Model | Primary Distinguishing Domain |
|---:|---|---|---|
| 0 | **Clean ($H_0$)** | QPSK / OFDM / DSSS + AWGN | Baseline CFAR energy & noise floor |
| 1 | **Barrage Noise** | Full-band complex Gaussian noise | High Spectral Flatness ($\text{SFM} \approx 1$), Gaussian ($C_{40}\approx 0$) |
| 2 | **Partial-Band Noise** | Band-limited Gaussian noise ($\rho \in [0.15, 0.40]$) | High sub-band variance, Gaussian ($C_{40}\approx 0$) |
| 3 | **Single-Tone (CW)** | Stationary complex sinusoid | 1 CFAR PSD peak, high Peak/Median PSD, low SFM |
| 4 | **Multi-Tone (Comb)** | $3\text{–}6$ simultaneous tones | Multiple isolated CFAR PSD peaks |
| 5 | **Sweep (Chirp)** | Linear FM frequency sweep | Low **per-frame STFT SFM** + consistent peak-frequency drift |
| 6 | **Pulsed Burst** | Time-gated bursts ($D \in [0.12, 0.32]$) | High temporal **excess kurtosis** & block burst ratio |
| 7 | **Modulated Jammer** | Band-limited BPSK/QPSK interferer | Non-zero **4th-Order Cumulants ($|C_{40}|, |C_{42}|$)** & **Cyclostationary peaks** |

---

## 2. Signal Processing & Statistical Pipeline
1. **Stage 1 — Binary Detection ($H_0$ vs $H_1$):**
   - **CFAR Energy Detector:** $T_E = \frac{1}{N}\sum |r[n]|^2 / P_{\text{ref}}$
   - **Spectral-Max GLRT:** $\max(P_{\text{Welch}}) / P_{25\%\text{-floor}}$ (catches low-JSR narrowband tones)
   - **Temporal Burstiness & Jarque–Bera Normality Test** (catches low-duty pulsed bursts)
2. **Stage 2 — 18-Feature DSP Vector:**
   - *Time-domain:* `log_power_ratio`, `excess_kurtosis`, `envelope_cv`, `papr_db`, `active_duty_ratio`, `block_peak_to_median_db`
   - *Frequency-domain (Welch PSD):* `sfm_global`, `spectral_entropy`, `occupied_bw_ratio`, `subband_var_norm`, `cfar_peak_count`, `peak_to_median_psd_db`
   - *Time–Frequency (STFT):* `sfm_stft_mean`, `inst_freq_span`, `sweep_consistency`
   - *Higher-Order & Cyclostationary:* `cumulant_c40_mag`, `cumulant_c42_mag`, `cyclic_peak_ratio`
3. **Stage 3 — Dual Classification:**
   - **Analytical Statistical Decision Tree** (white-box rules with human-readable trace)
   - **Statistical ML Models** (`LDA`, `Gaussian Naive Bayes`, `RBF-SVM`, `Random Forest`) trained on the same 18 features

---

## 3. Quick Start

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Unit Tests
```bash
pytest -v
```

### Run Full Monte Carlo Benchmark & Generate PPT/Report Figures
```bash
python main.py benchmark
python main.py deep-analysis
```
Generates `outputs/benchmark_results.json`, `outputs/analysis/*.csv` (ANOVA F-ranking, ablation study, per-class Precision/Recall/F1, class feature statistics), and 10 high-resolution plots in `outputs/figures/`:
- `01_jammer_signatures.png` (Time + Welch PSD + STFT gallery)
- `02_detection_roc_pd.png` (ROC curves & $P_d$ vs JSR)
- `03_feature_separability.png` (2D feature cluster projections)
- `04_confusion_matrices.png` (Analytical vs LDA vs RBF-SVM)
- `05_accuracy_vs_jsr.png` (Accuracy across $-5$ to $+20\text{ dB}$ JSR)
- `06_ber_vs_jsr.png` (QPSK vs OFDM vs DSSS processing gain)
- `07_ablation_and_feature_importance.png` (Domain ablation + ANOVA F-ranking)
- `08_snr_jsr_heatmap.png` (SNR $\times$ JSR operating-regime heatmaps)
- `09_host_modulation_analysis.png` (Accuracy & BER across QPSK, OFDM, DSSS)
- `10_statistical_distributions.png` (Empirical feature density histograms)

See [RESULTS_AND_ANALYSIS.md](file:///c:/Users/gopal/Desktop/dmc_pbl/RESULTS_AND_ANALYSIS.md) for the complete written quantitative analysis for your DMC PBL report and viva.

### Launch Interactive Presentation Dashboard (Sim + Live ESP32)
```bash
python main.py demo
```
Open `http://127.0.0.1:8050` in any browser.

### Analyze a Single Frame via CLI
```bash
python main.py analyze --host qpsk --jammer sweep --snr 15 --jsr 8
```

---

## 4. Optional ESP32 Hardware-in-the-Loop (HIL)
See [hardware/WIRING_AND_SETUP.md](hardware/WIRING_AND_SETUP.md) for the dual-ESP32 DAC→RC Filter→ADC wiring diagram and Arduino sketches (`hardware/esp32_tx_jammer/` and `hardware/esp32_rx_adc/`).
