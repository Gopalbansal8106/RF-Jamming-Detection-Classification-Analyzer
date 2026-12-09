"""Command-line entry point for RF Jamming Detection & Classification."""

import argparse
from pathlib import Path
import json

from jam_detect.classifiers.analytical import AnalyticalJammingClassifier
from jam_detect.classifiers.ml_models import StatisticalMLClassifier, build_training_dataset
from jam_detect.config import CLASS_DISPLAY_NAMES, CLASS_NAMES, DEFAULT_CONFIG, HOST_TYPES
from jam_detect.dsp.features import extract_features
from jam_detect.evaluation.benchmark import run_full_benchmark
from jam_detect.evaluation.deep_analysis import run_deep_analysis
from jam_detect.evaluation.plots import generate_all_plots
from jam_detect.signals.jammers import compute_ber, simulate_frame


def cmd_benchmark(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    print("Running Monte Carlo benchmark (training + ROC + confusion matrices + BER)...")
    summary = run_full_benchmark(
        output_dir=out_dir,
        samples_per_class_train=args.train_samples,
        samples_per_class_test=args.test_samples,
    )
    print("Generating publication-quality figures...")
    fig_paths = generate_all_plots(summary, output_dir=out_dir)

    print("\n=== Classification Accuracy Summary (8 Classes, JSR 0-20 dB) ===")
    for model_name, acc in summary["accuracies"].items():
        print(f"  {model_name:14s}: {acc * 100:6.2f}%")

    print("\n=== Detection ROC AUC (JSR = -7 dB) ===")
    for det_name, roc in summary["roc_jsr_0db"].items():
        print(f"  {det_name:14s}: {roc['auc']:.4f}")

    print("\nSaved figures:")
    for p in fig_paths:
        print(f"  - {p}")


def cmd_analyze(args: argparse.Namespace) -> None:
    cfg = DEFAULT_CONFIG
    sim = simulate_frame(
        host_type=args.host,
        jammer_type=args.jammer,
        snr_db=args.snr,
        jsr_db=args.jsr,
        cfg=cfg,
    )
    rx = sim["rx"]
    feats = extract_features(rx, fs=cfg.fs)
    ana = AnalyticalJammingClassifier(fs=cfg.fs)
    ana_pred, details = ana.predict_one(rx, features=feats)

    model_path = Path(args.output_dir) / "models" / f"{args.model}.pkl"
    if model_path.exists():
        ml = StatisticalMLClassifier.load(model_path)
    else:
        X, y = build_training_dataset(samples_per_class=50, cfg=cfg)
        ml = StatisticalMLClassifier(model_type=args.model).fit(X, y)
    probs = ml.predict_proba_dict(feats)
    ml_pred = max(probs.items(), key=lambda kv: kv[1])[0]
    ber = compute_ber(rx, sim["host_meta"])

    output = {
        "host": args.host,
        "true_jammer": CLASS_DISPLAY_NAMES[args.jammer],
        "snr_db": args.snr,
        "jsr_db": args.jsr,
        "ber": round(ber, 5),
        "detection": details["detection"],
        "analytical_prediction": CLASS_DISPLAY_NAMES[ana_pred],
        "ml_prediction": CLASS_DISPLAY_NAMES[ml_pred],
        "ml_confidence": round(probs[ml_pred], 4),
        "decision_trace": details["trace"],
    }
    print(json.dumps(output, indent=2))


def cmd_demo(args: argparse.Namespace) -> None:
    from app.server import run_server

    run_server(host=args.host_addr, port=args.port, output_dir=Path(args.output_dir))


def cmd_deep_analysis(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    print("Running deep statistical, ablation, SNR-JSR, and host-link analysis...")
    res = run_deep_analysis(output_dir=out_dir)

    print("\n=== Domain Ablation Study (8-Class Accuracy) ===")
    for domain, scores in res["ablation"].items():
        print(
            f"  {domain:32s} | LDA={scores['lda']*100:5.1f}% | "
            f"SVM={scores['svm']*100:5.1f}% | RF={scores['rf']*100:5.1f}%"
        )

    print("\n=== Top 8 Features by ANOVA F-Statistic ===")
    for row in res["anova_ranking"][:8]:
        print(
            f"  {row['feature']:25s} | F={row['anova_f']:9.1f} | MI={row['mutual_info']:.3f}"
        )

    print("\n=== CFAR False-Alarm Calibration Check ===")
    for r in res["pfa_calibration"]:
        print(
            f"  Target Pfa={r['target_pfa']:.2f} -> Energy={r['empirical_energy_pfa']:.3f}, "
            f"Composite={r['empirical_composite_pfa']:.3f}"
        )

    print("\nSaved analysis tables & figures to outputs/analysis/ and outputs/figures/07-10*.png")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RF Jamming Detection & Classification (DSP + Statistical Analysis)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("benchmark", help="Run Monte Carlo benchmark and generate figures")
    p_bench.add_argument("--output-dir", default="outputs")
    p_bench.add_argument("--train-samples", type=int, default=120)
    p_bench.add_argument("--test-samples", type=int, default=50)
    p_bench.set_defaults(func=cmd_benchmark)

    p_ana = sub.add_parser("analyze", help="Simulate and analyze a single frame via CLI")
    p_ana.add_argument("--host", choices=HOST_TYPES, default="qpsk")
    p_ana.add_argument("--jammer", choices=CLASS_NAMES, default="sweep")
    p_ana.add_argument("--snr", type=float, default=15.0)
    p_ana.add_argument("--jsr", type=float, default=10.0)
    p_ana.add_argument("--model", choices=["lda", "gnb", "svm", "rf"], default="svm")
    p_ana.add_argument("--output-dir", default="outputs")
    p_ana.set_defaults(func=cmd_analyze)

    p_demo = sub.add_parser("demo", help="Launch interactive web dashboard (Sim + ESP32 HIL)")
    p_demo.add_argument("--host-addr", default="127.0.0.1")
    p_demo.add_argument("--port", type=int, default=8050)
    p_demo.add_argument("--output-dir", default="outputs")
    p_demo.set_defaults(func=cmd_demo)

    p_deep = sub.add_parser("deep-analysis", help="Run ablation, ANOVA, SNR-JSR grid, and host analysis")
    p_deep.add_argument("--output-dir", default="outputs")
    p_deep.set_defaults(func=cmd_deep_analysis)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
