"""Publication-quality Matplotlib visualizations for project report & presentation."""

from pathlib import Path
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jam_detect.config import CLASS_DISPLAY_NAMES, CLASS_NAMES, DEFAULT_CONFIG, SignalConfig
from jam_detect.dsp.features import FEATURE_NAMES, compute_spectrogram_data, compute_welch_psd
from jam_detect.signals.jammers import simulate_frame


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


def plot_jammer_signatures(
    out_path: Path, cfg: SignalConfig = DEFAULT_CONFIG, seed: int = 7
) -> None:
    """Create 8-class Time, Welch PSD, and STFT Spectrogram signature gallery."""
    _apply_clean_style()
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(CLASS_NAMES), 3, figsize=(14, 21), constrained_layout=True)

    for row, cls_name in enumerate(CLASS_NAMES):
        sim = simulate_frame("qpsk", cls_name, snr_db=15.0, jsr_db=10.0, cfg=cfg, rng=rng)
        rx = sim["rx"]
        t_ms = np.arange(len(rx)) / cfg.fs * 1e3

        # Col 0: Time Envelope
        ax0 = axes[row, 0]
        ax0.plot(t_ms, np.abs(rx), lw=0.8, color="#1f77b4")
        ax0.set_ylabel(CLASS_DISPLAY_NAMES[cls_name], fontweight="bold", fontsize=9)
        if row == 0:
            ax0.set_title("Time Envelope |r[n]|")
        if row == len(CLASS_NAMES) - 1:
            ax0.set_xlabel("Time (ms)")

        # Col 1: Welch PSD
        ax1 = axes[row, 1]
        freqs, psd = compute_welch_psd(rx, fs=cfg.fs, nperseg=256)
        ax1.plot(freqs / 1e3, 10.0 * np.log10(psd), lw=1.0, color="#d62728")
        if row == 0:
            ax1.set_title("Welch PSD (dB/Hz)")
        if row == len(CLASS_NAMES) - 1:
            ax1.set_xlabel("Frequency (kHz)")

        # Col 2: STFT Spectrogram
        ax2 = axes[row, 2]
        sf, st, spec = compute_spectrogram_data(rx, fs=cfg.fs, nperseg=128, noverlap=96)
        ax2.pcolormesh(
            st * 1e3,
            sf / 1e3,
            10.0 * np.log10(spec),
            shading="gouraud",
            cmap="inferno",
        )
        if row == 0:
            ax2.set_title("STFT Spectrogram (dB)")
        if row == len(CLASS_NAMES) - 1:
            ax2.set_xlabel("Time (ms)")

    fig.suptitle(
        "8-Class RF Jamming Signatures Across Time, Frequency & Time-Frequency Domains (QPSK, SNR=15 dB, JSR=10 dB)",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_detection_performance(summary: Dict[str, Any], out_path: Path) -> None:
    """Plot ROC curves (JSR=0 dB) and Pd vs JSR (Pfa=0.05)."""
    _apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    roc = summary["roc_jsr_0db"]
    styles = [
        ("composite", "Composite Detector (Energy + Peak + Burst)", "#2ca02c", "-"),
        ("spectral_peak", "Spectral-Max GLRT Detector", "#ff7f0e", "--"),
        ("energy", "CFAR Energy Detector", "#1f77b4", ":"),
    ]
    for key, label, col, ls in styles:
        ax1.plot(
            roc[key]["fpr"],
            roc[key]["tpr"],
            ls=ls,
            lw=2.2,
            color=col,
            label=f"{label} (AUC={roc[key]['auc']:.3f})",
        )
    ax1.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
    ax1.set_xlabel("Probability of False Alarm ($P_{fa}$)")
    ax1.set_ylabel("Probability of Detection ($P_d$)")
    ax1.set_title("Detection ROC Curve (Low-JSR = -7 dB, SNR = 15 dB)")
    ax1.legend(loc="lower right", fontsize=8.5)

    pd_data = summary["pd_vs_jsr"]
    jsr = pd_data["jsr_db"]
    for key, label, col, ls in styles:
        ax2.plot(jsr, pd_data[key], marker="o", ls=ls, lw=2.0, color=col, label=label)
    ax2.set_xlabel("Jammer-to-Signal Ratio (JSR, dB)")
    ax2.set_ylabel("Probability of Detection ($P_d$)")
    ax2.set_title("Probability of Detection vs. JSR ($P_{fa} = 0.05$)")
    ax2.set_ylim(-0.02, 1.05)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_feature_separability(
    X_test: np.ndarray, y_test: np.ndarray, out_path: Path
) -> None:
    """Plot 4 key 2D statistical/DSP feature projections separating all 8 classes."""
    _apply_clean_style()
    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    pairs = [
        ("sfm_global", "sfm_stft_mean", "Global SFM vs. Per-Frame STFT SFM (Sweep vs. Barrage)"),
        ("excess_kurtosis", "block_peak_to_median_db", "Kurtosis vs. Block Burst Ratio (Pulsed Isolation)"),
        ("subband_var_norm", "cumulant_c40_mag", "Sub-Band Variance vs. |C40| Cumulant (Modulated vs. Partial-Band)"),
        ("cfar_peak_count", "peak_to_median_psd_db", "CFAR Spectral Peak Count vs. Peak/Median PSD (Tone vs. Multi-Tone)"),
    ]
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(CLASS_NAMES)))

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    for ax, (fx, fy, title) in zip(axes.ravel(), pairs):
        for c_idx, cls_name in enumerate(CLASS_NAMES):
            mask = y_test == c_idx
            ax.scatter(
                X_test[mask, idx[fx]],
                X_test[mask, idx[fy]],
                s=22,
                alpha=0.72,
                color=colors[c_idx],
                label=CLASS_DISPLAY_NAMES[cls_name],
            )
        ax.set_xlabel(fx)
        ax.set_ylabel(fy)
        ax.set_title(title, fontsize=10)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "DSP & Statistical Feature Separability Across All 8 Jamming Classes",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(summary: Dict[str, Any], out_path: Path) -> None:
    """Plot side-by-side normalized confusion matrices for Analytical Rules, LDA, and SVM."""
    _apply_clean_style()
    models = [
        ("analytical", "Analytical Statistical Rules"),
        ("lda", "Linear Discriminant Analysis (LDA)"),
        ("svm", "RBF-SVM on DSP Features"),
    ]
    short_labels = ["Clean", "Barrage", "PartBand", "1-Tone", "M-Tone", "Sweep", "Pulsed", "Modulated"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)

    for ax, (key, title) in zip(axes, models):
        cm = np.asarray(summary["confusion_matrices"][key], dtype=np.float64)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        cm_norm = cm / row_sums * 100.0
        acc = summary["accuracies"][key] * 100.0

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(len(short_labels)))
        ax.set_yticks(range(len(short_labels)))
        ax.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=8.5)
        ax.set_yticklabels(short_labels, fontsize=8.5)
        ax.set_title(f"{title}\n(Overall Acc: {acc:.1f}%)", fontsize=10.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

        for i in range(cm_norm.shape[0]):
            for j in range(cm_norm.shape[1]):
                val = cm_norm[i, j]
                if val >= 1.0:
                    ax.text(
                        j,
                        i,
                        f"{val:.0f}",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="white" if val > 55 else "black",
                    )

    fig.colorbar(im, ax=axes, shrink=0.82, label="Recall (%)")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_accuracy_vs_jsr(summary: Dict[str, Any], out_path: Path) -> None:
    """Plot classification accuracy across JSR = -5 to +20 dB for all classifiers."""
    _apply_clean_style()
    acc_data = summary["acc_vs_jsr"]
    jsr = acc_data["jsr_db"]
    models = [
        ("analytical", "Analytical Statistical Tree", "#1f77b4", "-"),
        ("lda", "LDA (Bayesian Linear)", "#ff7f0e", "--"),
        ("gnb", "Gaussian Naive Bayes", "#9467bd", ":"),
        ("svm", "RBF-SVM", "#2ca02c", "-."),
        ("rf", "Random Forest", "#d62728", "-"),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 5), constrained_layout=True)
    for key, label, col, ls in models:
        vals = [v * 100.0 for v in acc_data["models"][key]]
        ax.plot(jsr, vals, marker="o", ls=ls, lw=2.0, color=col, label=label)

    ax.set_xlabel("Jammer-to-Signal Ratio (JSR, dB)")
    ax.set_ylabel("8-Class Classification Accuracy (%)")
    ax.set_title("Classification Accuracy vs. JSR (QPSK / OFDM / DSSS Mixed, SNR = 15 dB)")
    ax.set_ylim(0, 102)
    ax.legend(loc="lower right")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_ber_vs_jsr(summary: Dict[str, Any], out_path: Path) -> None:
    """Plot BER vs JSR comparing QPSK, OFDM, and DSSS resilience."""
    _apply_clean_style()
    ber_data = summary["ber_vs_jsr"]
    jsr = ber_data["jsr_db"]
    jammers = [("barrage", "Barrage Noise"), ("single_tone", "Single-Tone CW"), ("pulsed", "Pulsed Burst")]
    host_styles = [
        ("qpsk", "QPSK", "#1f77b4", "o"),
        ("ofdm", "OFDM (64-FFT)", "#ff7f0e", "s"),
        ("dsss", "DSSS (Barker-7, Gp=8.5 dB)", "#2ca02c", "^"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), constrained_layout=True, sharey=True)
    for ax, (jt, j_title) in zip(axes, jammers):
        for h_key, h_label, col, mk in host_styles:
            vals = np.maximum(ber_data["ber"][h_key][jt], 1e-4)
            ax.semilogy(jsr, vals, marker=mk, lw=2.0, color=col, label=h_label)
        ax.set_title(f"Under {j_title}")
        ax.set_xlabel("JSR (dB)")
        ax.set_ylim(1e-4, 0.6)
        ax.legend(fontsize=8.5)
    axes[0].set_ylabel("Bit Error Rate (BER)")
    fig.suptitle(
        "Communication Link Degradation vs. JSR (DSSS Processing Gain vs. QPSK & OFDM)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def generate_all_plots(
    summary: Dict[str, Any],
    output_dir: Path = Path("outputs"),
    cfg: SignalConfig = DEFAULT_CONFIG,
) -> List[Path]:
    """Generate all 6 evaluation & presentation figures into outputs/figures/."""
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    npz = np.load(output_dir / "test_features.npz")

    paths = [
        fig_dir / "01_jammer_signatures.png",
        fig_dir / "02_detection_roc_pd.png",
        fig_dir / "03_feature_separability.png",
        fig_dir / "04_confusion_matrices.png",
        fig_dir / "05_accuracy_vs_jsr.png",
        fig_dir / "06_ber_vs_jsr.png",
    ]
    plot_jammer_signatures(paths[0], cfg=cfg)
    plot_detection_performance(summary, paths[1])
    plot_feature_separability(npz["X_test"], npz["y_test"], paths[2])
    plot_confusion_matrices(summary, paths[3])
    plot_accuracy_vs_jsr(summary, paths[4])
    plot_ber_vs_jsr(summary, paths[5])
    return paths
