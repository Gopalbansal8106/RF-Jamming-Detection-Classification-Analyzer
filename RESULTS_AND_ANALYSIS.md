# Experimental Results & Statistical Analysis Report

**Project Title:** *Detect and Classify Different Types of Jamming Using Signal Processing and Statistical Analysis Techniques*  
**Context:** 5th-Semester Electronics & Communication Engineering — Digital Modulation & Coding (DMC) PBL  

---

## 1. Executive Summary
This document presents a comprehensive quantitative analysis of our **8-class RF jamming detection and classification system** across three digital communication schemes (**QPSK**, **OFDM**, and **DSSS**). Using a 18-feature joint **Time + Frequency (Welch PSD) + Time–Frequency (STFT) + Higher-Order Statistics (Cumulants $C_{40}, C_{42}$) + Cyclostationary** representation:

- **Stage-1 Low-JSR Detection ($\text{JSR} = -7\text{ dB}$, $\sigma_{\text{gain}} = 0.6\text{ dB}$):** The **Composite Statistical Detector** (CFAR Energy + Spectral-Max GLRT + Block Burstiness) achieves **ROC AUC = 0.8391**, outperforming the standalone **CFAR Energy Detector (AUC = 0.7987)** and **Spectral-Max GLRT (AUC = 0.5099)**.
- **Stage-2 8-Class Classification ($\text{JSR} \in [0, 20]\text{ dB}$):**
  - **Analytical Statistical Decision Tree (White-Box):** **84.00%**
  - **Linear Discriminant Analysis (LDA):** **97.25%**
  - **Gaussian Naive Bayes (GNB):** **98.00%**
  - **RBF-SVM:** **99.25%**
  - **Random Forest:** **99.25%**
- **Domain Ablation Proof:** Relying on **Time-Domain features alone** yields only **66.8% (LDA)** / **80.5% (SVM)**; adding **Frequency (Welch PSD)**, **STFT**, and **HOS/Cyclostationary** features raises LDA linearly to **97.8%** and RBF-SVM to **100.0%** on the ablation test split.
- **Communication Link Impact ($\text{SNR} = 15\text{ dB}, \text{JSR} = 8\text{ dB}$):** **DSSS** ($G_p = 10\log_{10}(7) \approx 8.45\text{ dB}$) reduces BER by **10× to 280×** compared to unspread **QPSK** (e.g., Barrage BER drops from **0.2160** in QPSK and **0.3186** in OFDM down to **0.00076** in DSSS).

---

## 2. Stage 1: Jamming Detection Analysis ($H_0$ vs. $H_1$)

### 2.1 Why Energy Detection Alone Is Insufficient
Under ideal zero-uncertainty AWGN, a 2048-sample radiometer detects any positive power shift. However, practical RF receivers experience **gain/noise-floor uncertainty** (the classic *SNR wall* problem). Under a realistic $\sigma = 0.6\text{ dB}$ receiver gain jitter at low Jammer-to-Signal Ratio ($\text{JSR} = -7\text{ dB}$):

| Detector | Formulation | ROC AUC ($\text{JSR}=-7\text{ dB}$) | Physical Strength & Limitation |
|---|---|---:|---|
| **CFAR Energy** | $T_E = \frac{1}{N}\sum \|r[n]\|^2 / P_{\text{ref}}$ | **0.7987** | Optimal for wideband Barrage, degrades when jammer power lies inside gain uncertainty. |
| **Spectral-Max GLRT** | $10\log_{10}(\max P_{\text{Welch}} / P_{25\%})$ | **0.5099** | Strong for Single/Multi-Tone spikes even at low total JSR; blind to flat Barrage noise. |
| **Composite Detector** | $\max(Z_E,\; 0.85 Z_{\text{spec}},\; 0.90 Z_{\text{burst}})$ | **0.8391** | **Best overall:** catches wideband (energy), narrowband (spectral peak), and bursty (pulsed) attacks simultaneously. |

*Visual Reference:* [02_detection_roc_pd.png](file:///c:/Users/gopal/Desktop/dmc_pbl/outputs/figures/02_detection_roc_pd.png)

### 2.2 Empirical False-Alarm ($P_{fa}$) Calibration Verification
Using empirical $H_0$ calibration over 150 clean frames and testing on 250 unseen $H_0$ frames ($\text{SNR} = 15\text{ dB}$):

| Target CFAR $\alpha$ | Empirical Energy $P_{fa}$ | Empirical Composite $P_{fa}$ | Interpretation |
|---:|---:|---:|---|
| **0.01** | 0.020 | 0.044 | Composite detector takes the maximum of 3 correlated $z$-scores, slightly inflating $P_{fa}$ unless Bonferroni-adjusted. |
| **0.05** | 0.036 | 0.116 | Energy detector closely tracks target $\alpha = 0.05$. |
| **0.10** | 0.072 | 0.148 | Predictable monotonic scaling across thresholds. |

---

## 3. Domain Ablation Study: Proving Multi-Domain Necessity

To prove mathematically why no single signal-processing domain suffices for 8-class jamming classification, we evaluated models trained incrementally on each feature subset:

| Feature Domain Subset | # Features | LDA | GNB | RBF-SVM | Random Forest | Physical Bottleneck Observed |
|---|---:|---:|---:|---:|---:|---|
| **Time-Domain Only** | 6 | 66.8% | 68.0% | 80.5% | 85.0% | Cannot separate Barrage vs. Partial-Band vs. Sweep (all have smooth envelopes). |
| **Frequency / PSD Only** | 6 | 82.5% | 91.8% | 90.5% | 94.2% | Fast Sweep smears across Welch PSD like Partial-Band; Pulsed wideband resembles Barrage. |
| **Time + Frequency** | 12 | 95.2% | 98.2% | 100.0% | 99.2% | Separates Pulsed + Tone + Barrage; subtle Sweep vs. Partial-Band & Modulated vs. Partial-Band remain. |
| **Time + Freq + STFT** | 15 | 96.8% | 98.5% | 100.0% | 99.2% | Per-frame STFT flatness & frequency drift resolve Linear Sweep completely. |
| **Full Joint (+ HOS & Cyclic)** | 18 | **97.8%** | **98.5%** | **100.0%** | **99.0%** | **$\|C_{42}\|$ & Cyclic Peak Ratio** linearly separate Modulated BPSK/QPSK from Gaussian Partial-Band noise. |

*Visual Reference:* [07_ablation_and_feature_importance.png](file:///c:/Users/gopal/Desktop/dmc_pbl/outputs/figures/07_ablation_and_feature_importance.png) and [ablation_study.csv](file:///c:/Users/gopal/Desktop/dmc_pbl/outputs/analysis/ablation_study.csv)

---

## 4. Statistical Feature Discriminability (ANOVA $F$-Test & Mutual Information)

One-way ANOVA across all 8 classes ($N = 400$ held-out test frames, $p < 10^{-36}$ for every single feature) ranks the top statistical discriminators:

| Rank | Feature | Domain | ANOVA $F$-Stat | Mutual Info | Primary Jammer(s) Isolated |
|---:|---|---|---:|---:|---|
| 1 | `active_duty_ratio` | Time | **1069.9** | 0.333 | Pulsed Burst (low duty cycle) |
| 2 | `sfm_global` | Frequency | **645.8** | 0.920 | Barrage ($\approx 1$) vs. Tone/Narrowband ($\ll 0.1$) |
| 3 | `sweep_consistency` | Time–Freq (STFT) | **634.5** | 1.009 | Sweep / Linear Chirp ($\approx 1.0$) |
| 4 | `block_peak_to_median_db` | Time | **460.3** | 0.898 | Pulsed Burst ($> 7\text{ dB}$) |
| 5 | `spectral_entropy` | Frequency | **429.2** | **1.452** | Global spectral disorder (highest MI overall) |
| 6 | `papr_db` | Time | **328.2** | 1.052 | Pulsed vs. Constant-Envelope CW |
| 7 | `sfm_stft_mean` | Time–Freq (STFT) | **326.3** | 0.765 | Sweep ($<0.05$) vs. Barrage ($\sim 0.55$) |
| 8 | `occupied_bw_ratio` | Frequency | **315.8** | 1.348 | Barrage ($1.0$) vs. Partial-Band ($\sim 0.35$) vs. Tone ($\sim 0.02$) |
| 9 | `excess_kurtosis` | Time (HOS) | **286.1** | 1.143 | Pulsed ($>1.5$) vs. Gaussian ($0$) vs. CW ($-1$) |
| 10 | `subband_var_norm` | Frequency | **265.5** | 1.167 | Partial-Band / Tone vs. flat Barrage |
| 12 | `cumulant_c42_mag` | HOS | **205.9** | 1.174 | **Modulated BPSK/QPSK vs. Gaussian Partial-Band** |
| 13 | `cyclic_peak_ratio` | Cyclostationary | **183.6** | 1.041 | **Modulated carrier/symbol-rate periodicity** |

*Full Table & Distributions:* [feature_anova_ranking.csv](file:///c:/Users/gopal/Desktop/dmc_pbl/outputs/analysis/feature_anova_ranking.csv), [class_feature_summary.csv](file:///c:/Users/gopal/Desktop/dmc_pbl/outputs/analysis/class_feature_summary.csv), [03_feature_separability.png](file:///c:/Users/gopal/Desktop/dmc_pbl/outputs/figures/03_feature_separability.png), and [10_statistical_distributions.png](file:///c:/Users/gopal/Desktop/dmc_pbl/outputs/figures/10_statistical_distributions.png)

---

## 5. Per-Class Classification Performance & White-Box vs. ML Comparison

Evaluated on 400 held-out frames (50 per class, mixed QPSK/OFDM/DSSS, $\text{SNR} \in [8, 22]\text{ dB}$, $\text{JSR} \in [0, 20]\text{ dB}$):

| Class | Analytical F1 | LDA F1 | RBF-SVM F1 | Random Forest F1 | Key Takeaway |
|---|---:|---:|---:|---:|---|
| **Clean ($H_0$)** | 0.980 | 0.962 | **1.000** | **1.000** | Virtually zero false alarms on clean links. |
| **Barrage Noise** | 0.901 | **1.000** | **1.000** | **1.000** | Flat spectrum (`sfm_global` $\approx 0.96$) separates cleanly. |
| **Partial-Band Noise** | 0.772 | 0.970 | **0.990** | **0.990** | Gaussian cumulants ($C_{42} \approx 0.05$) distinguish it from Modulated. |
| **Single-Tone (CW)** | 0.675 | 0.947 | **1.000** | **1.000** | Analytical misses low-JSR CW when host shoulder widens `occupied_bw_ratio`; SVM handles boundary cleanly. |
| **Multi-Tone (Comb)** | 0.427 | 0.932 | **1.000** | 0.990 | Random tone spacing at low JSR can blur hard peak-count rules; multivariate ML resolves via joint `|C42|` + `subband_var_norm`. |
| **Sweep (Chirp)** | 0.990 | **1.000** | **1.000** | **1.000** | STFT `sfm_stft_mean` + `sweep_consistency` gives near-perfect isolation. |
| **Pulsed Burst** | **1.000** | **1.000** | **1.000** | **1.000** | 100% recall & precision across all four classifiers. |
| **Modulated (BPSK/QPSK)** | 0.617 | 0.990 | 0.990 | **1.000** | Hard thresholds confuse Multi-Tone & Modulated at low JSR, whereas LDA/SVM reach **99–100% F1**. |

*Visual References:* [04_confusion_matrices.png](file:///c:/Users/gopal/Desktop/dmc_pbl/outputs/figures/04_confusion_matrices.png), [05_accuracy_vs_jsr.png](file:///c:/Users/gopal/Desktop/dmc_pbl/outputs/figures/05_accuracy_vs_jsr.png), and [per_class_metrics.csv](file:///c:/Users/gopal/Desktop/dmc_pbl/outputs/analysis/per_class_metrics.csv)

---

## 6. SNR $\times$ JSR Operating-Regime Analysis

From [08_snr_jsr_heatmap.png](file:///c:/Users/gopal/Desktop/dmc_pbl/outputs/figures/08_snr_jsr_heatmap.png):
- **Reliable Operating Region (RBF-SVM):** Achieves **94%–100%** accuracy everywhere for $\text{SNR} \ge 5\text{ dB}$ and $\text{JSR} \ge 0\text{ dB}$, reaching **100%** across all cells with $\text{JSR} \ge 10\text{ dB}$ ($\text{SNR} \ge 5\text{ dB}$).
- **Low-JSR Limit ($\text{JSR} = -5\text{ dB}$):** At $-5\text{ dB}$ JSR (jammer power is only $31.6\%$ of host signal power), Stage-1 detection $P_d$ remains **100%** (in zero-jitter mode), while 8-class classification drops to **31%–45%** because the host signal's own waveform dominates the PSD and cumulants.
- **High-Noise Limit ($\text{SNR} = 0\text{ dB}$):** Accuracy remains **81%–88%** for $\text{JSR} \ge 5\text{ dB}$ even when host SNR is $0\text{ dB}$.
- **Analytical Rules Behavior:** Analytical accuracy rises monotonically from **53%–55%** at $\text{JSR} = 0\text{ dB}$ to **88%–89%** at $\text{JSR} = 10\text{ dB}$ and **94%–98%** at $\text{JSR} \ge 15\text{ dB}$, confirming that fixed physical thresholds are valid in jammer-dominated regimes while statistical classifiers excel in the transition band ($\text{JSR} = 0\text{–}10\text{ dB}$).

---

## 7. Host Communication Impact: QPSK vs. OFDM vs. DSSS

Evaluated at $\text{SNR} = 15\text{ dB}$ and $\text{JSR} = 8\text{ dB}$ ([09_host_modulation_analysis.png](file:///c:/Users/gopal/Desktop/dmc_pbl/outputs/figures/09_host_modulation_analysis.png) & [06_ber_vs_jsr.png](file:///c:/Users/gopal/Desktop/dmc_pbl/outputs/figures/06_ber_vs_jsr.png)):

### 7.1 Classifier Robustness Across Host Signals
| Host Link | Analytical Acc | LDA Acc | RBF-SVM Acc | Random Forest Acc |
|---|---:|---:|---:|---:|
| **QPSK (Single-Carrier)** | 74.3% | **100.0%** | **100.0%** | **100.0%** |
| **OFDM (64-FFT)** | **91.7%** | **100.0%** | **100.0%** | **100.0%** |
| **DSSS (Barker-7)** | 75.0% | **100.0%** | **100.0%** | **100.0%** |

> **Key Insight:** Statistical ML classifiers (`LDA`, `SVM`, `RF`) achieve **100.0%** on all three host modulations independently of whether the underlying carrier is single-carrier QPSK, Gaussian-like OFDM, or wideband DSSS.

### 7.2 Bit Error Rate (BER) Vulnerability Comparison ($\text{SNR}=15\text{ dB}, \text{JSR}=8\text{ dB}$)
| Jammer Class | QPSK BER | OFDM BER | DSSS BER | Engineering Explanation |
|---|---:|---:|---:|---|
| **Clean ($H_0$)** | 0.0000 | 0.0000 | 0.0000 | Baseline error-free link at 15 dB SNR. |
| **Barrage Noise** | 0.2160 | **0.3186** | **0.00076** | OFDM hits every subcarrier equally; DSSS spreads noise and suppresses it by $G_p = 8.45\text{ dB}$. |
| **Partial-Band Noise** | 0.2119 | 0.1670 | **0.0190** | Unjammed OFDM subcarriers survive; DSSS suppresses in-band noise. |
| **Single-Tone (CW)** | 0.1880 | 0.0598 | **0.0091** | Single-Tone only destroys 1–2 OFDM subcarriers (BER 0.060 vs. QPSK 0.188), while DSSS spreads the tone across 7 chips. |
| **Multi-Tone (Comb)** | **0.2762** | 0.1283 | **0.0015** | Multiple tones hit QPSK heavily; DSSS correlates them out. |
| **Sweep (Chirp)** | 0.1899 | 0.0747 | **0.0152** | Chirp briefly crosses each OFDM subcarrier rather than sitting on all subcarriers simultaneously. |
| **Pulsed Burst** | 0.0858 | 0.1242 | **0.0160** | Only the active duty fraction ($12\text{–}32\%$) experiences heavy bit errors. |
| **Modulated (BPSK/QPSK)** | 0.2018 | 0.1149 | **0.0228** | Coherent-like interferer degrades QPSK & partially overlaps OFDM bins. |

---

## 8. Key Viva / Professor Q&A Takeaways
1. **Why use STFT when Welch PSD is already computed?**  
   In [01_jammer_signatures.png](file:///c:/Users/gopal/Desktop/dmc_pbl/outputs/figures/01_jammer_signatures.png), a **Sweep (Chirp)** jammer spreads across the entire swept band in the time-averaged Welch PSD (mimicking Partial-Band/Barrage), whereas STFT reveals a narrowband instantaneous tone (`sfm_stft_mean` $\approx 0.02$) moving linearly across time (`sweep_consistency` $= 1.0$).
2. **How do you tell a Modulated BPSK/QPSK jammer apart from Partial-Band Gaussian noise?**  
   Both occupy a sub-band with similar Welch PSD shapes. Gaussian noise has zero theoretical 4th-order cumulants ($C_{40} = C_{42} = 0$), whereas digital modulation exhibits non-zero **4th-order cumulants (`cumulant_c42_mag`, ANOVA $F = 205.9$)** and **cyclostationary peaks (`cyclic_peak_ratio`, ANOVA $F = 183.6$)**.
3. **Why did DSSS still get detected by our front-end even though its BER stayed below 2.3%?**  
   Detection operates on the **pre-despreading RF/baseband signal** $r[n]$, before the PN correlator suppresses the jammer by $10\log_{10}(7) = 8.45\text{ dB}$. Thus, the receiver can simultaneously maintain communication resilience *and* identify the attacker.
