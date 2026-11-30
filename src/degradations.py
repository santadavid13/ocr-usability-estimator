import cv2
import numpy as np


def _apply_shadow(img: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
    h, w = img.shape[:2]
    # Linear gradient shadow across a random angle
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    grad = np.cos(angle) * (x / w - 0.5) + np.sin(angle) * (y / h - 0.5)
    grad = (grad - grad.min()) / (grad.max() - grad.min() + 1e-6)
    mask = 1.0 - strength * grad
    return np.clip(img.astype(np.float32) * mask[..., None], 0, 255).astype(np.uint8)


def _apply_occlusions(img: np.ndarray, rng: np.random.Generator, n_boxes: int) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for _ in range(n_boxes):
        bw = int(rng.uniform(0.08, 0.25) * w)
        bh = int(rng.uniform(0.04, 0.15) * h)
        x0 = int(rng.integers(0, max(1, w - bw)))
        y0 = int(rng.integers(0, max(1, h - bh)))
        color = int(rng.choice([0, 255]))  # black ink blot or whiteout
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
    """Apply random parameterized degradations. Returns (degraded_rgb, params_dict)."""
    rng = np.random.default_rng(seed)
    img = img_rgb.copy()
    h, w = img.shape[:2]

    # Sample an overall severity bucket to populate the full 0.0-1.0 usability range
    severity = str(rng.choice(["clean", "mild", "medium", "heavy"], p=[0.10, 0.30, 0.35, 0.25]))
    params = {"seed": int(seed), "severity": severity, "ops": []}

    if severity == "clean":
        return img, params

    # 1. Small rotation
    if rng.random() < 0.5:
        max_deg = {"mild": 2.0, "medium": 5.0, "heavy": 10.0}[severity]
        angle = float(rng.uniform(-max_deg, max_deg))
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))
        params["ops"].append(f"rot:{angle:.1f}")

    # 2. Downsampling (strong OCR killer)
    if rng.random() < 0.5:
        scale_range = {"mild": (0.65, 0.9), "medium": (0.35, 0.65), "heavy": (0.18, 0.35)}[severity]
        scale = float(rng.uniform(*scale_range))
        small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        params["ops"].append(f"down:{scale:.2f}")

    # 3. Gaussian or Motion Blur (strong OCR killer)
    if rng.random() < 0.6:
        k_choices = {"mild": [3], "medium": [5, 7], "heavy": [9, 11, 15]}[severity]
        k = int(rng.choice(k_choices))
        if rng.random() < 0.6:
            img = cv2.GaussianBlur(img, (k, k), 0)
            params["ops"].append(f"gblur:{k}")
        else:
            img = _apply_motion_blur(img, k, rng)
            params["ops"].append(f"mblur:{k}")

    # 4. Reduced contrast & Shadows
    if rng.random() < 0.45:
        alpha = float(rng.uniform({"mild": 0.7, "medium": 0.45, "heavy": 0.25}[severity], 0.95))
        beta = float(rng.uniform(0, 40))
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        params["ops"].append(f"contrast:{alpha:.2f}")

    if rng.random() < 0.4:
        strength = float(rng.uniform(0.2, {"mild": 0.4, "medium": 0.65, "heavy": 0.85}[severity]))
        img = _apply_shadow(img, rng, strength)
        params["ops"].append(f"shadow:{strength:.2f}")

    # 5. Additive Gaussian noise
    if rng.random() < 0.45:
        sigma = float(rng.uniform(5, {"mild": 15, "medium": 35, "heavy": 65}[severity]))
        noise = rng.normal(0, sigma, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        params["ops"].append(f"noise:{sigma:.0f}")

    # 6. Text occlusions
    if rng.random() < 0.35:
        n_boxes = int(rng.integers(1, {"mild": 2, "medium": 4, "heavy": 7}[severity]))
        img = _apply_occlusions(img, rng, n_boxes)
        params["ops"].append(f"occ:{n_boxes}")

    # 7. JPEG compression artifacts
    if rng.random() < 0.5:
        q_range = {"mild": (40, 75), "medium": (15, 40), "heavy": (5, 18)}[severity]
        q = int(rng.integers(*q_range))
        _, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        img = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        params["ops"].append(f"jpeg:{q}")

    return img, params
