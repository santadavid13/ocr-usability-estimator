import cv2
import numpy as np


def _apply_shadow(img: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    grad = np.cos(angle) * (x / w - 0.5) + np.sin(angle) * (y / h - 0.5)
    grad = (grad - grad.min()) / (grad.max() - grad.min() + 1e-6)
    mask = 1.0 - strength * grad
    return np.clip(img.astype(np.float32) * mask[..., None], 0, 255).astype(np.uint8)


def _apply_glare(img: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
    h, w = img.shape[:2]
    cx, cy = rng.uniform(0.15 * w, 0.85 * w), rng.uniform(0.15 * h, 0.85 * h)
    radius = rng.uniform(0.15, 0.35) * min(h, w)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    dist2 = ((x - cx) ** 2 + (y - cy) ** 2) / (2 * radius ** 2)
    spot = np.exp(-dist2) * (255.0 * strength)
    return np.clip(img.astype(np.float32) + spot[..., None], 0, 255).astype(np.uint8)


def _apply_occlusions(img: np.ndarray, rng: np.random.Generator, n_boxes: int) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for _ in range(n_boxes):
        bw = int(rng.uniform(0.05, 0.14) * w)
        bh = int(rng.uniform(0.03, 0.08) * h)
        x0 = int(rng.integers(0, max(1, w - bw)))
        y0 = int(rng.integers(0, max(1, h - bh)))
        color = int(rng.choice([0, 255]))
        out[y0 : y0 + bh, x0 : x0 + bw] = color
    return out


def _apply_motion_blur(img: np.ndarray, ksize: int, rng: np.random.Generator) -> np.ndarray:
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    if rng.random() < 0.5:
        kernel[ksize // 2, :] = 1.0 / ksize
    else:
        kernel[:, ksize // 2] = 1.0 / ksize
    return cv2.filter2D(img, -1, kernel)


def degrade_image(img_rgb: np.ndarray, seed: int) -> tuple[np.ndarray, dict]:
    """Calibrated degradations matching real-world distribution (mean ~0.75, med ~0.82, minimal 0.0 spike)."""
    rng = np.random.default_rng(seed)
    img = img_rgb.copy()
    h, w = img.shape[:2]

    severity = str(rng.choice(["clean", "mild", "medium", "heavy"], p=[0.06, 0.42, 0.47, 0.05]))
    params = {"seed": int(seed), "severity": severity, "ops": []}

    if severity == "clean":
        return img, params

    all_ops = ["rot", "down", "blur", "low_light", "shadow", "glare", "noise", "occ", "jpeg"]
    n_ops = {"mild": 1, "medium": 2, "heavy": 2}[severity]
    chosen = rng.choice(all_ops, size=n_ops, replace=False)

    if "rot" in chosen:
        max_deg = {"mild": 2.5, "medium": 4.0, "heavy": 6.0}[severity]
        angle = float(rng.uniform(-max_deg, max_deg))
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))
        params["ops"].append(f"rot:{angle:.1f}")

    if "down" in chosen:
        scale_range = {"mild": (0.65, 0.82), "medium": (0.52, 0.68), "heavy": (0.42, 0.52)}[severity]
        scale = float(rng.uniform(*scale_range))
        small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        params["ops"].append(f"down:{scale:.2f}")

    if "blur" in chosen:
        k_choices = {"mild": [3], "medium": [3], "heavy": [5]}[severity]
        k = int(rng.choice(k_choices))
        if rng.random() < 0.6:
            img = cv2.GaussianBlur(img, (k, k), 0)
            params["ops"].append(f"gblur:{k}")
        else:
            img = _apply_motion_blur(img, k, rng)
            params["ops"].append(f"mblur:{k}")

    if "low_light" in chosen:
        alpha = float(rng.uniform({"mild": 0.55, "medium": 0.42, "heavy": 0.30}[severity], 0.78))
        img = np.clip(img.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        params["ops"].append(f"lowlight:{alpha:.2f}")

    if "shadow" in chosen:
        strength = float(rng.uniform(0.18, {"mild": 0.38, "medium": 0.55, "heavy": 0.68}[severity]))
        img = _apply_shadow(img, rng, strength)
        params["ops"].append(f"shadow:{strength:.2f}")

    if "glare" in chosen:
        strength = float(rng.uniform(0.22, {"mild": 0.45, "medium": 0.68, "heavy": 0.85}[severity]))
        img = _apply_glare(img, rng, strength)
        params["ops"].append(f"glare:{strength:.2f}")

    if "noise" in chosen:
        sigma = float(rng.uniform(5, {"mild": 13, "medium": 22, "heavy": 32}[severity]))
        noise = rng.normal(0, sigma, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        params["ops"].append(f"noise:{sigma:.0f}")

    if "occ" in chosen:
        n_boxes = int(rng.integers(1, {"mild": 2, "medium": 3, "heavy": 4}[severity]))
        img = _apply_occlusions(img, rng, n_boxes)
        params["ops"].append(f"occ:{n_boxes}")

    if "jpeg" in chosen:
        q_range = {"mild": (35, 62), "medium": (20, 38), "heavy": (14, 22)}[severity]
        q = int(rng.integers(*q_range))
        _, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        img = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        params["ops"].append(f"jpeg:{q}")

    return img, params
