"""Monte Carlo benchmarking and publication-quality plotting."""

from jam_detect.evaluation.benchmark import run_full_benchmark
from jam_detect.evaluation.deep_analysis import run_deep_analysis
from jam_detect.evaluation.plots import generate_all_plots

__all__ = ["run_full_benchmark", "generate_all_plots", "run_deep_analysis"]
