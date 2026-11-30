import re
import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def normalize_text(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def compute_cer_and_usability(ocr_text: str, ref_text: str) -> tuple[float, float]:
    ref = normalize_text(ref_text)
    ocr = normalize_text(ocr_text)
    if len(ref) == 0:
        return 1.0, 0.0
    ed = Levenshtein.distance(ocr, ref)
    cer = ed / len(ref)
    usability = 1.0 - float(np.clip(cer, 0.0, 1.0))
    return float(cer), usability


def evaluate_predictions(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
    }
