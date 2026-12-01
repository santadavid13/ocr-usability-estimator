from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from tqdm import tqdm


def extract_features(img_path: str):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return [np.nan] * 6
    # Resize to 512px max side for consistent, fast feature extraction
    h, w = img.shape
    scale = 512.0 / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    mean_b = float(img.mean())
    std_c = float(img.std())
    lap_var = float(cv2.Laplacian(img, cv2.CV_64F).var())
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    edge_mag = float(np.mean(np.hypot(gx, gy)))
    dark_ratio = float((img < 50).mean())
    bright_ratio = float((img > 240).mean())
    return [mean_b, std_c, lap_var, edge_mag, dark_ratio, bright_ratio]


def eval_preds(y_true, y_pred, name: str):
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rho = spearmanr(y_true, y_pred).statistic
    print(f"{name:32s} | RMSE: {rmse:.4f} | MAE: {mae:.4f} | Spearman: {rho:.4f}")


def main():
    df = pd.read_csv("data/labels_split.csv")
    img_paths = [str(Path("data/images") / f) for f in df["filename"]]

    print("Extracting image features for synthetic dataset...")
    with ProcessPoolExecutor(max_workers=4) as ex:
        feats = list(tqdm(ex.map(extract_features, img_paths, chunksize=50), total=len(img_paths)))

    feat_cols = ["brightness", "contrast", "lap_var", "edge_mag", "dark_ratio", "bright_ratio"]
    X = pd.DataFrame(feats, columns=feat_cols)
    y = df["usability"].values

    tr = df["split"] == "train"
    te = df["split"] == "test"

    print("\n--- SYNTHETIC TEST SET ---")
    mean_pred = np.full(te.sum(), y[tr].mean())
    eval_preds(y[te], mean_pred, "Constant Mean Baseline")

    model = HistGradientBoostingRegressor(max_iter=300, max_depth=6, random_state=42)
    model.fit(X[tr], y[tr])
    syn_pred = np.clip(model.predict(X[te]), 0.0, 1.0)
    eval_preds(y[te], syn_pred, "Handcrafted + GBDT (Syn)")

    # Zero-shot evaluation on Real Dataset
    real_csv = Path("data/real/train.csv")
    real_img_dir = Path("data/real/train")
    if real_csv.exists() and real_img_dir.exists():
        df_real = pd.read_csv(real_csv)
        df_real = df_real[df_real["eval_ok"] == 1].dropna(subset=["usability"]).reset_index(drop=True)
        real_paths = [str(real_img_dir / f"{iid}.jpg") for iid in df_real["image_id"]]

        print("\nExtracting image features for real dataset...")
        with ProcessPoolExecutor(max_workers=4) as ex:
            r_feats = list(tqdm(ex.map(extract_features, real_paths, chunksize=30), total=len(real_paths)))

        X_real = pd.DataFrame(r_feats, columns=feat_cols)
        valid = ~X_real["brightness"].isna()
        if valid.sum() > 0:
            y_real = df_real.loc[valid, "usability"].values
            print(f"\n--- REAL DATASET ZERO-SHOT (n={valid.sum()}) ---")
            eval_preds(y_real, np.full(len(y_real), y[tr].mean()), "Constant Mean Baseline")
            real_pred = np.clip(model.predict(X_real[valid]), 0.0, 1.0)
            eval_preds(y_real, real_pred, "Handcrafted + GBDT (Zero-Shot)")


if __name__ == "__main__":
    main()
