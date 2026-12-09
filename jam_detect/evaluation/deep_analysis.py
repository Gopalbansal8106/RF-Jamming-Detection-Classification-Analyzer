"""Deep statistical, ablation, SNR-vs-JSR, and host-modulation results analysis."""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from jam_detect.classifiers.analytical import AnalyticalJammingClassifier
from jam_detect.classifiers.ml_models import StatisticalMLClassifier, build_training_dataset
from jam_detect.config import CLASS_DISPLAY_NAMES, CLASS_NAMES, DEFAULT_CONFIG, HOST_TYPES, SignalConfig
from jam_detect.dsp.detectors import calibrate_h0_thresholds, composite_detection_score
from jam_detect.dsp.features import FEATURE_NAMES, extract_features_batch
from jam_detect.signals.jammers import compute_ber, simulate_frame

# Feature domain groupings for ablation study
DOMAIN_GROUPS: Dict[str, List[str]] = {
    "Time-Domain Only (6)": [
        "log_power_ratio",
        "excess_kurtosis",
        "envelope_cv",
        "papr_db",
        "active_duty_ratio",
        "block_peak_to_median_db",
    ],
    "Frequency/PSD Only (6)": [
        "sfm_global",
        "spectral_entropy",
        "occupied_bw_ratio",
        "subband_var_norm",
        "cfar_peak_count",
        "peak_to_median_psd_db",
    ],
    "Time + Frequency (12)": [
        "log_power_ratio",
        "excess_kurtosis",
        "envelope_cv",
        "papr_db",
        "active_duty_ratio",
        "block_peak_to_median_db",
        "sfm_global",
        "spectral_entropy",
        "occupied_bw_ratio",
        "subband_var_norm",
        "cfar_peak_count",
        "peak_to_median_psd_db",
    ],
    "Time + Freq + STFT (15)": [
        "log_power_ratio",
        "excess_kurtosis",
        "envelope_cv",
        "papr_db",
        "active_duty_ratio",
        "block_peak_to_median_db",
        "sfm_global",
        "spectral_entropy",
        "occupied_bw_ratio",
        "subband_var_norm",
        "cfar_peak_count",
        "peak_to_median_psd_db",
        "sfm_stft_mean",
        "inst_freq_span",
        "sweep_consistency",
    ],
    "Full Joint (+ HOS & Cyclic, 18)": list(FEATURE_NAMES),
}


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            "axes.edgecolor": "#cccccc",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
        }
    )


def run_ablation_study(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Measure 8-class accuracy across progressive DSP feature domains."""
    idx_map = {name: i for i, name in enumerate(FEATURE_NAMES)}
    results: Dict[str, Dict[str, float]] = {}

    for group_name, cols in DOMAIN_GROUPS.items():
        col_idx = [idx_map[c] for c in cols]
        Xtr_sub = X_train[:, col_idx]
        Xte_sub = X_test[:, col_idx]
        group_scores: Dict[str, float] = {}
        for mtype in ("lda", "gnb", "svm", "rf"):
            clf = StatisticalMLClassifier(model_type=mtype, random_state=42).fit(Xtr_sub, y_train)
            preds = clf.predict(Xte_sub)
            y_true_names = [CLASS_NAMES[int(i)] for i in y_test]
            group_scores[mtype] = float(accuracy_score(y_true_names, preds))
        results[group_name] = group_scores
    return results


def compute_feature_anova_and_mi(
    X: np.ndarray, y: np.ndarray
) -> List[Dict[str, Any]]:
    """Compute ANOVA F-statistic, p-value, and Mutual Information for each DSP feature."""
    f_vals, p_vals = f_classif(X, y)
    mi_vals = mutual_info_classif(X, y, random_state=42)
    rows = []
    for i, name in enumerate(FEATURE_NAMES):
        rows.append(
            {
                "feature": name,
                "anova_f": float(f_vals[i]),
                "p_value": float(p_vals[i]),
                "mutual_info": float(mi_vals[i]),
            }
        )
    rows.sort(key=lambda r: r["anova_f"], reverse=True)
    return rows


def compute_class_feature_summary(
    X: np.ndarray, y: np.ndarray
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """Compute per-class mean and std for all 18 features."""
    summary: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for c_idx, cls_name in enumerate(CLASS_NAMES):
        sub = X[y == c_idx]
        summary[cls_name] = {
            fname: (float(np.mean(sub[:, fi])), float(np.std(sub[:, fi])))
            for fi, fname in enumerate(FEATURE_NAMES)
        }
    return summary


def compute_per_class_metrics(
    test_frames: List[np.ndarray],
    X_test: np.ndarray,
    y_test: np.ndarray,
    calibration: Dict[str, Any],
    models: Dict[str, StatisticalMLClassifier],
    fs: float,
) -> List[Dict[str, Any]]:
    """Compute per-class Precision, Recall, and F1-score for Analytical, LDA, and SVM."""
    y_true_names = [CLASS_NAMES[int(i)] for i in y_test]
    ana = AnalyticalJammingClassifier(fs=fs, calibration=calibration)
    preds_map = {
        "analytical": ana.predict(test_frames),
        "lda": models["lda"].predict(X_test),
        "svm": models["svm"].predict(X_test),
        "rf": models["rf"].predict(X_test),
    }

    rows: List[Dict[str, Any]] = []
    for model_name, y_pred in preds_map.items():
        p, r, f1, sup = precision_recall_fscore_support(
            y_true_names, y_pred, labels=CLASS_NAMES, zero_division=0
        )
        for ci, cls_name in enumerate(CLASS_NAMES):
            rows.append(
                {
                    "model": model_name,
                    "class": cls_name,
                    "precision": float(p[ci]),
                    "recall": float(r[ci]),
                    "f1": float(f1[ci]),
                    "support": int(sup[ci]),
                }
            )
    return rows


def evaluate_snr_jsr_grid(
    models: Dict[str, StatisticalMLClassifier],
    calibration: Dict[str, Any],
    cfg: SignalConfig = DEFAULT_CONFIG,
    seed: int = 707,
) -> Dict[str, Any]:
    """Evaluate 8-class SVM accuracy and Composite Pd across (SNR x JSR) operating grid."""
    rng = np.random.default_rng(seed)
    snr_grid = [0.0, 5.0, 10.0, 15.0, 20.0]
    jsr_grid = [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0]
    n_per_cls = 8

    svm_acc = np.zeros((len(snr_grid), len(jsr_grid)), dtype=np.float64)
    ana_acc = np.zeros((len(snr_grid), len(jsr_grid)), dtype=np.float64)
    pd_comp = np.zeros((len(snr_grid), len(jsr_grid)), dtype=np.float64)

    ana = AnalyticalJammingClassifier(fs=cfg.fs, calibration=calibration)

    for si, snr in enumerate(snr_grid):
        for ji, jsr in enumerate(jsr_grid):
            frames, labels = [], []
            jam_hits = 0
            jam_total = 0
            for cls_name in CLASS_NAMES:
                for k in range(n_per_cls):
                    rx = simulate_frame(
                        host_type=HOST_TYPES[k % len(HOST_TYPES)],
                        jammer_type=cls_name,
                        snr_db=snr,
                        jsr_db=jsr,
                        cfg=cfg,
                        rng=rng,
                    )["rx"]
                    frames.append(rx)
                    labels.append(cls_name)
                    if cls_name != "clean":
                        sc = composite_detection_score(
                            rx,
                            fs=cfg.fs,
                            ref_power=calibration["ref_power"],
                            h0_stats=calibration["h0_stats"],
                        )
                        jam_hits += int(sc["composite_score"] > calibration["gamma_composite"])
                        jam_total += 1
            X_cell = extract_features_batch(frames, fs=cfg.fs, ref_power=calibration["ref_power"])
            svm_acc[si, ji] = float(accuracy_score(labels, models["svm"].predict(X_cell)))
            ana_acc[si, ji] = float(accuracy_score(labels, ana.predict(frames)))
            pd_comp[si, ji] = jam_hits / max(jam_total, 1)

    return {
        "snr_grid": snr_grid,
        "jsr_grid": jsr_grid,
        "svm_accuracy": svm_acc.tolist(),
        "analytical_accuracy": ana_acc.tolist(),
        "composite_pd": pd_comp.tolist(),
    }


def evaluate_host_comparison(
    models: Dict[str, StatisticalMLClassifier],
    calibration: Dict[str, Any],
    cfg: SignalConfig = DEFAULT_CONFIG,
    seed: int = 808,
) -> Dict[str, Any]:
    """Compare classification accuracy and per-jammer BER across QPSK, OFDM, and DSSS."""
    rng = np.random.default_rng(seed)
    ana = AnalyticalJammingClassifier(fs=cfg.fs, calibration=calibration)

    host_acc: Dict[str, Dict[str, float]] = {}
    ber_table: Dict[str, Dict[str, float]] = {}

    for host in HOST_TYPES:
        frames, labels = [], []
        ber_table[host] = {}
        for cls_name in CLASS_NAMES:
            bers = []
            for _ in range(18):
                sim = simulate_frame(
                    host_type=host,
                    jammer_type=cls_name,
                    snr_db=15.0,
                    jsr_db=8.0,
                    cfg=cfg,
                    rng=rng,
                )
                frames.append(sim["rx"])
                labels.append(cls_name)
                bers.append(compute_ber(sim["rx"], sim["host_meta"]))
            ber_table[host][cls_name] = float(np.mean(bers))

        X_h = extract_features_batch(frames, fs=cfg.fs, ref_power=calibration["ref_power"])
        host_acc[host] = {
            "analytical": float(accuracy_score(labels, ana.predict(frames))),
            "lda": float(accuracy_score(labels, models["lda"].predict(X_h))),
            "svm": float(accuracy_score(labels, models["svm"].predict(X_h))),
            "rf": float(accuracy_score(labels, models["rf"].predict(X_h))),
        }

    return {"host_accuracy": host_acc, "ber_at_jsr_8db": ber_table}


def evaluate_pfa_calibration(
    cfg: SignalConfig = DEFAULT_CONFIG, seed: int = 909
) -> List[Dict[str, float]]:
    """Verify empirical false-alarm probability Pfa against target CFAR alpha."""
    rng = np.random.default_rng(seed)
    cal_frames = [
        simulate_frame(HOST_TYPES[i % 3], "clean", snr_db=15.0, cfg=cfg, rng=rng)["rx"]
        for i in range(150)
    ]
    eval_frames = [
        simulate_frame(HOST_TYPES[i % 3], "clean", snr_db=15.0, cfg=cfg, rng=rng)["rx"]
        for i in range(250)
    ]

    rows = []
    for alpha in (0.01, 0.05, 0.10):
        cal = calibrate_h0_thresholds(cal_frames, fs=cfg.fs, p_fa=alpha)
        fa_e = fa_c = 0
        for rx in eval_frames:
            st = composite_detection_score(
                rx, fs=cfg.fs, ref_power=cal["ref_power"], h0_stats=cal["h0_stats"]
            )
            fa_e += int(st["energy_ratio"] > cal["gamma_energy"])
            fa_c += int(st["composite_score"] > cal["gamma_composite"])
        rows.append(
            {
                "target_pfa": alpha,
                "empirical_energy_pfa": fa_e / len(eval_frames),
                "empirical_composite_pfa": fa_c / len(eval_frames),
            }
        )
    return rows


def _plot_ablation_and_anova(
    ablation: Dict[str, Dict[str, float]],
    anova_rows: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    _apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), constrained_layout=True)

    groups = list(ablation.keys())
    x = np.arange(len(groups))
    width = 0.25
    for offset, (mkey, mlabel, col) in enumerate(
        [("lda", "LDA", "#ff7f0e"), ("svm", "RBF-SVM", "#1f77b4"), ("rf", "Random Forest", "#2ca02c")]
    ):
        vals = [ablation[g][mkey] * 100.0 for g in groups]
        ax1.bar(x + (offset - 1) * width, vals, width, label=mlabel, color=col, alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylabel("8-Class Accuracy (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Domain Ablation Study: Why Joint DSP + HOS Is Required")
    ax1.legend(loc="lower right")

    top12 = anova_rows[:12][::-1]
    names = [r["feature"] for r in top12]
    fvals = [r["anova_f"] for r in top12]
    ax2.barh(names, fvals, color="#1d4ed8", alpha=0.85)
    ax2.set_xlabel("ANOVA F-Statistic (Higher = Stronger Class Separation)")
    ax2.set_title("Top 12 Most Discriminative DSP & Statistical Features")

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_snr_jsr_heatmaps(grid: Dict[str, Any], out_path: Path) -> None:
    _apply_clean_style()
    snr = grid["snr_grid"]
    jsr = grid["jsr_grid"]
    panels = [
        (np.asarray(grid["svm_accuracy"]) * 100.0, "RBF-SVM 8-Class Accuracy (%)", "YlGnBu"),
        (np.asarray(grid["analytical_accuracy"]) * 100.0, "Analytical Rules Accuracy (%)", "YlOrRd"),
        (np.asarray(grid["composite_pd"]) * 100.0, "Composite Detector Pd (%)", "Greens"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)
    for ax, (mat, title, cmap) in zip(axes, panels):
        im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=100, origin="lower", aspect="auto")
        ax.set_xticks(range(len(jsr)))
        ax.set_yticks(range(len(snr)))
        ax.set_xticklabels([f"{int(j)}" for j in jsr])
        ax.set_yticklabels([f"{int(s)}" for s in snr])
        ax.set_xlabel("JSR (dB)")
        ax.set_ylabel("SNR (dB)")
        ax.set_title(title)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                ax.text(
                    j,
                    i,
                    f"{val:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if val > 62 else "black",
                )
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle("Operating-Regime Analysis Across SNR and JSR", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_host_analysis(host_data: Dict[str, Any], out_path: Path) -> None:
    _apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0), constrained_layout=True)

    hosts = HOST_TYPES
    x = np.arange(len(hosts))
    w = 0.2
    for idx, (mkey, mlabel, col) in enumerate(
        [
            ("analytical", "Analytical", "#64748b"),
            ("lda", "LDA", "#ff7f0e"),
            ("svm", "RBF-SVM", "#1d4ed8"),
            ("rf", "Random Forest", "#15803d"),
        ]
    ):
        vals = [host_data["host_accuracy"][h][mkey] * 100.0 for h in hosts]
        ax1.bar(x + (idx - 1.5) * w, vals, w, label=mlabel, color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels([h.upper() for h in hosts])
    ax1.set_ylabel("8-Class Accuracy (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Classification Robustness Across Host Modulations (SNR=15 dB, JSR=8 dB)")
    ax1.legend(loc="lower right", fontsize=8.5)

    jammers = [c for c in CLASS_NAMES if c != "clean"]
    x2 = np.arange(len(jammers))
    w2 = 0.25
    for idx, (h, col) in enumerate([("qpsk", "#1d4ed8"), ("ofdm", "#d97706"), ("dsss", "#15803d")]):
        bers = [host_data["ber_at_jsr_8db"][h][j] for j in jammers]
        ax2.bar(x2 + (idx - 1) * w2, bers, w2, label=h.upper(), color=col)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([CLASS_DISPLAY_NAMES[j].split(" (")[0] for j in jammers], rotation=24, ha="right", fontsize=8.5)
    ax2.set_ylabel("Bit Error Rate (BER)")
    ax2.set_title("Link Vulnerability by Jammer Type (SNR=15 dB, JSR=8 dB)")
    ax2.legend()

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_statistical_distributions(
    X_test: np.ndarray, y_test: np.ndarray, out_path: Path
) -> None:
    _apply_clean_style()
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    specs = [
        ("sfm_stft_mean", "Per-Frame STFT Flatness", ["barrage", "partial_band", "sweep", "single_tone"]),
        ("excess_kurtosis", "Complex Excess Kurtosis", ["clean", "barrage", "single_tone", "pulsed"]),
        ("cumulant_c42_mag", "4th-Order Cumulant |C42|", ["barrage", "partial_band", "modulated", "single_tone"]),
        ("cyclic_peak_ratio", "Cyclostationary Peak Ratio", ["barrage", "partial_band", "modulated", "multi_tone"]),
    ]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for ax, (feat, title, cls_subset) in zip(axes.ravel(), specs):
        fi = idx[feat]
        for ci, cname in enumerate(cls_subset):
            vals = X_test[y_test == CLASS_NAMES.index(cname), fi]
            ax.hist(
                vals,
                bins=16,
                alpha=0.55,
                density=True,
                color=colors[ci],
                label=CLASS_DISPLAY_NAMES[cname],
                edgecolor="white",
            )
        ax.set_title(title)
        ax.set_xlabel(feat)
        ax.set_ylabel("Empirical Density")
        ax.legend(fontsize=8.5)

    fig.suptitle(
        "Empirical Statistical Distributions Explaining Feature Discrimination",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def run_deep_analysis(
    output_dir: Path = Path("outputs"),
    cfg: SignalConfig = DEFAULT_CONFIG,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run all statistical, ablation, operating-regime, and host-link analyses."""
    analysis_dir = output_dir / "analysis"
    fig_dir = output_dir / "figures"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load existing models & calibration if available, else train
    bench_file = output_dir / "benchmark_results.json"
    models_dir = output_dir / "models"
    if bench_file.exists() and (models_dir / "svm.pkl").exists():
        bench = json.loads(bench_file.read_text(encoding="utf-8"))
        calibration = bench["calibration"]
        models = {
            m: StatisticalMLClassifier.load(models_dir / f"{m}.pkl")
            for m in ("lda", "gnb", "svm", "rf")
        }
    else:
        rng = np.random.default_rng(seed)
        h0 = [
            simulate_frame(HOST_TYPES[i % 3], "clean", snr_db=15.0, cfg=cfg, rng=rng)["rx"]
            for i in range(120)
        ]
        calibration = calibrate_h0_thresholds(h0, fs=cfg.fs, p_fa=0.05)
        X_tr_tmp, y_tr_tmp = build_training_dataset(samples_per_class=100, cfg=cfg, seed=seed)
        models = {
            m: StatisticalMLClassifier(model_type=m, random_state=seed).fit(X_tr_tmp, y_tr_tmp)
            for m in ("lda", "gnb", "svm", "rf")
        }

    # Build dedicated train/test sets for ablation & deep statistics
    X_train, y_train = build_training_dataset(
        samples_per_class=100, snr_range=(6.0, 24.0), jsr_range=(0.0, 20.0), cfg=cfg, seed=seed + 10
    )

    rng = np.random.default_rng(seed + 20)
    test_frames: List[np.ndarray] = []
    y_test_list: List[int] = []
    for ci, cls_name in enumerate(CLASS_NAMES):
        for k in range(50):
            sim = simulate_frame(
                host_type=HOST_TYPES[k % len(HOST_TYPES)],
                jammer_type=cls_name,
                snr_db=float(rng.uniform(8.0, 22.0)),
                jsr_db=float(rng.uniform(0.0, 20.0)),
                cfg=cfg,
                rng=rng,
            )
            test_frames.append(sim["rx"])
            y_test_list.append(ci)
    y_test = np.asarray(y_test_list, dtype=np.int64)
    X_test = extract_features_batch(test_frames, fs=cfg.fs, ref_power=calibration["ref_power"])

    ablation = run_ablation_study(X_train, y_train, X_test, y_test)
    anova_rows = compute_feature_anova_and_mi(X_test, y_test)
    class_stats = compute_class_feature_summary(X_test, y_test)
    per_class_metrics = compute_per_class_metrics(
        test_frames, X_test, y_test, calibration, models, cfg.fs
    )
    snr_jsr_grid = evaluate_snr_jsr_grid(models, calibration, cfg=cfg, seed=seed + 30)
    host_comp = evaluate_host_comparison(models, calibration, cfg=cfg, seed=seed + 40)
    pfa_check = evaluate_pfa_calibration(cfg=cfg, seed=seed + 50)

    # Save CSV tables for direct insertion into PBL report / Excel
    with open(analysis_dir / "feature_anova_ranking.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["feature", "anova_f", "p_value", "mutual_info"])
        w.writeheader()
        w.writerows(anova_rows)

    with open(analysis_dir / "per_class_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "class", "precision", "recall", "f1", "support"])
        w.writeheader()
        w.writerows(per_class_metrics)

    with open(analysis_dir / "class_feature_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "feature", "mean", "std"])
        for cls_name in CLASS_NAMES:
            for fname in FEATURE_NAMES:
                m, s = class_stats[cls_name][fname]
                w.writerow([cls_name, fname, f"{m:.4f}", f"{s:.4f}"])

    with open(analysis_dir / "ablation_study.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["feature_domain", "lda", "gnb", "svm", "rf"])
        for g, sc in ablation.items():
            w.writerow([g, f"{sc['lda']:.4f}", f"{sc['gnb']:.4f}", f"{sc['svm']:.4f}", f"{sc['rf']:.4f}"])

    # Generate 4 additional analytical figures
    _plot_ablation_and_anova(ablation, anova_rows, fig_dir / "07_ablation_and_feature_importance.png")
    _plot_snr_jsr_heatmaps(snr_jsr_grid, fig_dir / "08_snr_jsr_heatmap.png")
    _plot_host_analysis(host_comp, fig_dir / "09_host_modulation_analysis.png")
    _plot_statistical_distributions(X_test, y_test, fig_dir / "10_statistical_distributions.png")

    deep_summary = {
        "ablation": ablation,
        "anova_ranking": anova_rows,
        "per_class_metrics": per_class_metrics,
        "snr_jsr_grid": snr_jsr_grid,
        "host_comparison": host_comp,
        "pfa_calibration": pfa_check,
        "class_feature_summary": class_stats,
    }
    with open(analysis_dir / "deep_analysis.json", "w", encoding="utf-8") as f:
        json.dump(deep_summary, f, indent=2)

    return deep_summary
