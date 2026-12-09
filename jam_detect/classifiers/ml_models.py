"""Classical statistical & pattern classifiers operating on DSP features."""

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from jam_detect.config import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_CONFIG, HOST_TYPES, IDX_TO_CLASS, SignalConfig
from jam_detect.dsp.features import FEATURE_NAMES, extract_features_batch
from jam_detect.signals.jammers import simulate_frame


def build_training_dataset(
    samples_per_class: int = 120,
    snr_range: Tuple[float, float] = (5.0, 25.0),
    jsr_range: Tuple[float, float] = (0.0, 20.0),
    host_types: Optional[List[str]] = None,
    cfg: SignalConfig = DEFAULT_CONFIG,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate labeled DSP feature matrix (X, y) across host types, SNRs, and JSRs."""
    rng = np.random.default_rng(seed)
    hosts = host_types or HOST_TYPES
    frames = []
    labels = []

    for cls_name in CLASS_NAMES:
        cls_idx = CLASS_TO_IDX[cls_name]
        for i in range(samples_per_class):
            host = hosts[i % len(hosts)]
            snr = float(rng.uniform(*snr_range))
            jsr = float(rng.uniform(*jsr_range))
            sim = simulate_frame(
                host_type=host,
                jammer_type=cls_name,
                snr_db=snr,
                jsr_db=jsr,
                cfg=cfg,
                rng=rng,
            )
            frames.append(sim["rx"])
            labels.append(cls_idx)

    X = extract_features_batch(frames, fs=cfg.fs)
    y = np.asarray(labels, dtype=np.int64)
    return X, y


class StatisticalMLClassifier:
    """Wrapper for statistical classifiers (LDA, GNB, SVM, Random Forest) on DSP features."""

    def __init__(self, model_type: str = "lda", random_state: int = 42) -> None:
        self.model_type = model_type.lower()
        self.random_state = random_state
        self.pipeline = self._build_pipeline(self.model_type, random_state)
        self.is_fitted = False

    @staticmethod
    def _build_pipeline(model_type: str, random_state: int) -> Pipeline:
        if model_type == "lda":
            clf = LinearDiscriminantAnalysis()
        elif model_type == "gnb":
            clf = GaussianNB()
        elif model_type == "svm":
            clf = SVC(kernel="rbf", C=3.0, probability=True, random_state=random_state)
        elif model_type == "rf":
            clf = RandomForestClassifier(
                n_estimators=120, max_depth=12, random_state=random_state
            )
        else:
            raise ValueError(
                f"Unknown model_type '{model_type}'. Choose from lda, gnb, svm, rf."
            )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "StatisticalMLClassifier":
        """Fit classifier on extracted DSP feature matrix X and integer labels y."""
        self.pipeline.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> List[str]:
        """Predict class names from feature matrix X."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before calling predict.")
        idx = self.pipeline.predict(X)
        return [IDX_TO_CLASS[int(i)] for i in idx]

    def predict_proba_dict(self, feat_dict: Dict[str, float]) -> Dict[str, float]:
        """Predict class probability distribution for a single extracted feature dict."""
        if not self.is_fitted:
            raise RuntimeError("Classifier must be fitted before calling predict_proba_dict.")
        x = np.array([[feat_dict[name] for name in FEATURE_NAMES]], dtype=np.float64)
        probs = self.pipeline.predict_proba(x)[0]
        return {IDX_TO_CLASS[i]: float(probs[i]) for i in range(len(probs))}

    def save(self, path: Path) -> None:
        """Persist fitted classifier to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model_type": self.model_type, "pipeline": self.pipeline}, f)

    @classmethod
    def load(cls, path: Path) -> "StatisticalMLClassifier":
        """Load fitted classifier from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(model_type=data["model_type"])
        obj.pipeline = data["pipeline"]
        obj.is_fitted = True
        return obj
