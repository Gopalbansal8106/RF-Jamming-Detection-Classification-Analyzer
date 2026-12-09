"""Monte Carlo simulation engine for detection ROC, classification accuracy, and BER."""

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc

from jam_detect.classifiers.analytical import AnalyticalJammingClassifier
from jam_detect.classifiers.ml_models import StatisticalMLClassifier, build_training_dataset
from jam_detect.config import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_CONFIG, HOST_TYPES, SignalConfig
from jam_detect.dsp.detectors import calibrate_h0_thresholds, composite_detection_score
from jam_detect.dsp.features import extract_features_batch
from jam_detect.signals.jammers import compute_ber, simulate_frame


def evaluate_detection_roc(
    snr_db: float = 15.0,
    jsr_db: float = -7.0,
    n_trials: int = 140,
    gain_uncertainty_db: float = 0.6,
    cfg: SignalConfig = DEFAULT_CONFIG,
    seed: int = 101,
) -> Dict[str, Any]:
    """Compute ROC curves (Pd vs Pfa) under realistic receiver gain/noise uncertainty."""
    rng = np.random.default_rng(seed)

    def _apply_gain_jitter(rx: np.ndarray) -> np.ndarray:
        g_db = float(rng.normal(0.0, gain_uncertainty_db))
        return rx * (10.0 ** (g_db / 20.0))

    h0_frames = [
        _apply_gain_jitter(
            simulate_frame(
                host_type=HOST_TYPES[i % len(HOST_TYPES)],
                jammer_type="clean",
                snr_db=snr_db,
                jsr_db=jsr_db,
                cfg=cfg,
                rng=rng,
            )["rx"]
        )
        for i in range(n_trials)
    ]
    cal = calibrate_h0_thresholds(h0_frames[: max(40, n_trials // 3)], fs=cfg.fs, p_fa=0.05)

    y_true = []
    scores_energy = []
    scores_spec = []
    scores_comp = []

    for rx in h0_frames:
        s = composite_detection_score(rx, fs=cfg.fs, ref_power=cal["ref_power"], h0_stats=cal["h0_stats"])
        y_true.append(0)
        scores_energy.append(s["energy_ratio"])
        scores_spec.append(s["spectral_peak_db"])
        scores_comp.append(s["composite_score"])

    jammers = [c for c in CLASS_NAMES if c != "clean"]
    for i in range(n_trials):
        jt = jammers[i % len(jammers)]
        ht = HOST_TYPES[i % len(HOST_TYPES)]
        rx = _apply_gain_jitter(
            simulate_frame(ht, jt, snr_db=snr_db, jsr_db=jsr_db, cfg=cfg, rng=rng)["rx"]
        )
        s = composite_detection_score(rx, fs=cfg.fs, ref_power=cal["ref_power"], h0_stats=cal["h0_stats"])
        y_true.append(1)
        scores_energy.append(s["energy_ratio"])
        scores_spec.append(s["spectral_peak_db"])
        scores_comp.append(s["composite_score"])

    roc_data = {}
    for name, sc in [
        ("energy", scores_energy),
        ("spectral_peak", scores_spec),
        ("composite", scores_comp),
    ]:
        fpr, tpr, _ = roc_curve(y_true, sc)
        roc_data[name] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auc": float(auc(fpr, tpr)),
        }
    return roc_data


def evaluate_pd_vs_jsr(
    jsr_list: List[float],
    snr_db: float = 15.0,
    p_fa: float = 0.05,
    n_trials: int = 70,
    gain_uncertainty_db: float = 0.6,
    cfg: SignalConfig = DEFAULT_CONFIG,
    seed: int = 202,
) -> Dict[str, Any]:
    """Evaluate Probability of Detection (Pd) vs JSR under receiver gain uncertainty."""
    rng = np.random.default_rng(seed)

    def _apply_gain_jitter(rx: np.ndarray) -> np.ndarray:
        g_db = float(rng.normal(0.0, gain_uncertainty_db))
        return rx * (10.0 ** (g_db / 20.0))

    h0_cal = [
        _apply_gain_jitter(
            simulate_frame(HOST_TYPES[i % len(HOST_TYPES)], "clean", snr_db=snr_db, cfg=cfg, rng=rng)["rx"]
        )
        for i in range(120)
    ]
    cal = calibrate_h0_thresholds(h0_cal, fs=cfg.fs, p_fa=p_fa)
    jammers = [c for c in CLASS_NAMES if c != "clean"]

    pd_energy, pd_spec, pd_comp = [], [], []
    for jsr in jsr_list:
        hits_e = hits_s = hits_c = 0
        for i in range(n_trials):
            rx = _apply_gain_jitter(
                simulate_frame(
                    HOST_TYPES[i % len(HOST_TYPES)],
                    jammers[i % len(jammers)],
                    snr_db=snr_db,
                    jsr_db=jsr,
                    cfg=cfg,
                    rng=rng,
                )["rx"]
            )
            st = composite_detection_score(
                rx, fs=cfg.fs, ref_power=cal["ref_power"], h0_stats=cal["h0_stats"]
            )
            hits_e += int(st["energy_ratio"] > cal["gamma_energy"])
            hits_s += int(st["spectral_peak_db"] > cal["gamma_spectral"])
            hits_c += int(st["composite_score"] > cal["gamma_composite"])
        pd_energy.append(hits_e / n_trials)
        pd_spec.append(hits_s / n_trials)
        pd_comp.append(hits_c / n_trials)

    return {
        "jsr_db": jsr_list,
        "energy": pd_energy,
        "spectral_peak": pd_spec,
        "composite": pd_comp,
    }


def evaluate_ber_vs_jsr(
    jsr_list: List[float],
    snr_db: float = 15.0,
    n_trials: int = 25,
    cfg: SignalConfig = DEFAULT_CONFIG,
    seed: int = 303,
) -> Dict[str, Any]:
    """Compare BER vs JSR across QPSK, OFDM, and DSSS under representative jammers."""
    rng = np.random.default_rng(seed)
    test_jammers = ["barrage", "single_tone", "pulsed"]
    results: Dict[str, Dict[str, List[float]]] = {}

    for host in HOST_TYPES:
        results[host] = {}
        for jt in test_jammers:
            bers = []
            for jsr in jsr_list:
                vals = []
                for _ in range(n_trials):
                    sim = simulate_frame(
                        host_type=host,
                        jammer_type=jt,
                        snr_db=snr_db,
                        jsr_db=jsr,
                        cfg=cfg,
                        rng=rng,
                    )
                    vals.append(compute_ber(sim["rx"], sim["host_meta"]))
                bers.append(float(np.mean(vals)))
            results[host][jt] = bers

    return {"jsr_db": jsr_list, "ber": results}


def run_full_benchmark(
    output_dir: Path = Path("outputs"),
    samples_per_class_train: int = 120,
    samples_per_class_test: int = 50,
    cfg: SignalConfig = DEFAULT_CONFIG,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train statistical classifiers, evaluate all metrics, and save artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    # 1. Calibrate H0 detector across host types & SNRs
    h0_cal = [
        simulate_frame(
            HOST_TYPES[i % len(HOST_TYPES)],
            "clean",
            snr_db=float(rng.uniform(8.0, 22.0)),
            cfg=cfg,
            rng=rng,
        )["rx"]
        for i in range(150)
    ]
    calibration = calibrate_h0_thresholds(h0_cal, fs=cfg.fs, p_fa=0.05)

    # 2. Build training dataset & fit statistical ML models
    X_train, y_train = build_training_dataset(
        samples_per_class=samples_per_class_train,
        snr_range=(6.0, 24.0),
        jsr_range=(0.0, 20.0),
        cfg=cfg,
        seed=seed,
    )
    ml_models: Dict[str, StatisticalMLClassifier] = {}
    for mtype in ["lda", "gnb", "svm", "rf"]:
        clf = StatisticalMLClassifier(model_type=mtype, random_state=seed).fit(X_train, y_train)
        clf.save(models_dir / f"{mtype}.pkl")
        ml_models[mtype] = clf

    analytical = AnalyticalJammingClassifier(fs=cfg.fs, calibration=calibration)

    # 3. Build held-out test set across JSR in [0, 20] dB
    test_frames = []
    y_test_names: List[str] = []
    for cls_name in CLASS_NAMES:
        for i in range(samples_per_class_test):
            sim = simulate_frame(
                host_type=HOST_TYPES[i % len(HOST_TYPES)],
                jammer_type=cls_name,
                snr_db=float(rng.uniform(8.0, 22.0)),
                jsr_db=float(rng.uniform(0.0, 20.0)),
                cfg=cfg,
                rng=rng,
            )
            test_frames.append(sim["rx"])
            y_test_names.append(cls_name)

    X_test = extract_features_batch(test_frames, fs=cfg.fs, ref_power=calibration["ref_power"])
    y_test_idx = [CLASS_TO_IDX[c] for c in y_test_names]

    accuracies: Dict[str, float] = {}
    conf_matrices: Dict[str, List[List[int]]] = {}

    pred_ana = analytical.predict(test_frames)
    accuracies["analytical"] = float(accuracy_score(y_test_names, pred_ana))
    conf_matrices["analytical"] = confusion_matrix(
        y_test_names, pred_ana, labels=CLASS_NAMES
    ).tolist()

    for mtype, clf in ml_models.items():
        pred_ml = clf.predict(X_test)
        accuracies[mtype] = float(accuracy_score(y_test_names, pred_ml))
        conf_matrices[mtype] = confusion_matrix(
            y_test_names, pred_ml, labels=CLASS_NAMES
        ).tolist()

    # 4. Accuracy vs JSR sweep
    jsr_acc_grid = [-5.0, 0.0, 3.0, 6.0, 10.0, 15.0, 20.0]
    acc_vs_jsr: Dict[str, List[float]] = {k: [] for k in ["analytical", "lda", "gnb", "svm", "rf"]}
    n_per_cls_jsr = 15
    for jsr in jsr_acc_grid:
        sub_frames, sub_labels = [], []
        for cls_name in CLASS_NAMES:
            for i in range(n_per_cls_jsr):
                sim = simulate_frame(
                    host_type=HOST_TYPES[i % len(HOST_TYPES)],
                    jammer_type=cls_name,
                    snr_db=15.0,
                    jsr_db=jsr,
                    cfg=cfg,
                    rng=rng,
                )
                sub_frames.append(sim["rx"])
                sub_labels.append(cls_name)
        X_sub = extract_features_batch(sub_frames, fs=cfg.fs, ref_power=calibration["ref_power"])
        acc_vs_jsr["analytical"].append(float(accuracy_score(sub_labels, analytical.predict(sub_frames))))
        for mtype, clf in ml_models.items():
            acc_vs_jsr[mtype].append(float(accuracy_score(sub_labels, clf.predict(X_sub))))

    # 5. Detection ROC, Pd vs JSR, and BER vs JSR
    roc_data = evaluate_detection_roc(snr_db=15.0, jsr_db=-7.0, n_trials=140, cfg=cfg, seed=seed + 1)
    pd_jsr = evaluate_pd_vs_jsr([-14.0, -10.0, -7.0, -5.0, -2.0, 0.0, 3.0, 6.0, 10.0], cfg=cfg, seed=seed + 2)
    ber_jsr = evaluate_ber_vs_jsr([-5.0, 0.0, 3.0, 6.0, 10.0, 15.0, 20.0], cfg=cfg, seed=seed + 3)

    summary = {
        "accuracies": accuracies,
        "confusion_matrices": conf_matrices,
        "acc_vs_jsr": {"jsr_db": jsr_acc_grid, "models": acc_vs_jsr},
        "roc_jsr_0db": roc_data,
        "pd_vs_jsr": pd_jsr,
        "ber_vs_jsr": ber_jsr,
        "calibration": calibration,
    }

    with open(output_dir / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save test features for scatter plots
    np.savez(
        output_dir / "test_features.npz",
        X_test=X_test,
        y_test=np.asarray(y_test_idx, dtype=np.int64),
    )

    return summary
