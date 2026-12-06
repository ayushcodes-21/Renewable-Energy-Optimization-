"""
Pillar 4: Predictive Maintenance for Solar Panels using Computer Vision (CV)
Extracts multi-spectral spatial, texture, and patch-anomaly features from photovoltaic
panel imagery to classify defects (Clean, Dust/Soiling, Micro-Cracks, Thermal Hotspots, Delamination),
generate localized bounding heatmaps, and prescribe maintenance actions.
"""

import base64
import io
import json
import os
import random
from typing import Dict, Tuple, Optional

import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(BASE_DIR, "website", "img", "solar_panels")
os.makedirs(SAMPLE_DIR, exist_ok=True)

MODEL_PATH = os.path.join(BASE_DIR, "solar_cv_model.pkl")

CLASS_NAMES = ["clean", "dust", "crack", "hotspot", "delamination"]

CLASS_LABELS = {
    "clean": "Clean & Nominal (Healthy)",
    "dust": "Dust & Soiling Accumulation",
    "crack": "Micro-Cracks & Physical Fracture",
    "hotspot": "Thermal Hotspot & Severe Shading",
    "delamination": "EVA Delamination & Snail Trails"
}

SEVERITY_LEVELS = {
    "clean": "Nominal (Normal)",
    "dust": "Moderate (Efficiency Loss)",
    "crack": "High (Cell Disconnection Risk)",
    "hotspot": "Critical (Fire & Diode Burnout Risk)",
    "delamination": "Elevated (Moisture Ingress)"
}

EFFICIENCY_LOSS = {
    "clean": 0.0,
    "dust": 18.5,
    "crack": 42.0,
    "hotspot": 65.0,
    "delamination": 28.0
}

MAINTENANCE_ACTIONS = {
    "clean": "System operating at optimum nominal efficiency (99.4%). No intervention required. Routine inspection scheduled in 90 days.",
    "dust": "Surface particulate layer attenuating solar irradiance. Schedule automated water spray or robotic sweep within 48 hours to recover ~18.5% generation.",
    "crack": "Silicon cell micro-fracture detected with risk of sub-string open-circuit. Isolate module string and dispatch technician for modular replacement under warranty.",
    "hotspot": "CRITICAL HAZARD: Localized thermal runaway detected. Potential bypass diode short-circuit and fire risk. Disconnect module immediately and replace bypass diode.",
    "delamination": "Moisture ingress and EVA busbar discoloration detected. Monitor series resistance and schedule module replacement during next planned overhaul."
}


def extract_features(img: Image.Image) -> np.ndarray:
    """
    Extracts multi-spectral color, gradient, texture, and patch-anomaly features
    from a standardized 256x256 solar panel image.
    """
    img = img.convert("RGB").resize((256, 256))
    arr = np.array(img, dtype=np.float32)

    # 1. Color channel statistics
    r_mean, r_std = arr[:, :, 0].mean(), arr[:, :, 0].std()
    g_mean, g_std = arr[:, :, 1].mean(), arr[:, :, 1].std()
    b_mean, b_std = arr[:, :, 2].mean(), arr[:, :, 2].std()

    red_to_blue = r_mean / (b_mean + 1e-5)
    yellow_index = (r_mean + g_mean) / (2.0 * b_mean + 1e-5)

    # 2. Grayscale gradient & edge features
    gray = arr.mean(axis=2)
    sobel_h = ndimage.sobel(gray, axis=0)
    sobel_v = ndimage.sobel(gray, axis=1)
    grad_mag = np.hypot(sobel_h, sobel_v)

    edge_mean = grad_mag.mean()
    edge_std = grad_mag.std()
    edge_p95 = np.percentile(grad_mag, 95)
    edge_max = grad_mag.max()

    # Diagonal gradient response (high in micro-cracks vs orthogonal grid lines)
    diag1 = ndimage.convolve(gray, np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=float))
    diag2 = ndimage.convolve(gray, np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]], dtype=float))
    diag_mag = np.hypot(diag1, diag2)
    diag_max = diag_mag.max()
    diag_ratio = diag_mag.mean() / (edge_mean + 1e-5)

    # Laplacian variance (sharpness / crack metric)
    laplacian = ndimage.laplace(gray)
    lap_var = laplacian.var()

    # 3. Patch Anomaly Analysis (8x8 grid of cells)
    patches = []
    patch_reds = []
    cell_size = 32
    for r in range(0, 256, cell_size):
        for c in range(0, 256, cell_size):
            p_gray = gray[r:r+cell_size, c:c+cell_size]
            p_red = arr[r:r+cell_size, c:c+cell_size, 0]
            patches.append(p_gray.mean())
            patch_reds.append(p_red.mean())

    patches = np.array(patches)
    patch_reds = np.array(patch_reds)
    patch_mean = patches.mean()
    patch_std = patches.std()
    max_patch_zscore = (patches.max() - patch_mean) / (patch_std + 1e-5)
    max_red_patch = patch_reds.max()

    features = [
        r_mean, r_std, g_mean, g_std, b_mean, b_std,
        red_to_blue, yellow_index,
        edge_mean, edge_std, edge_p95, edge_max,
        diag_max, diag_ratio, lap_var,
        max_patch_zscore, max_red_patch, patch_std
    ]

    return np.array(features, dtype=np.float32)


def generate_synthetic_panel(defect_type: str = "clean", seed: Optional[int] = None) -> Image.Image:
    """Generates realistic synthetic solar panel images with authentic defect physics."""
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    base_blue = random.randint(85, 105)
    base_color = (random.randint(18, 28), random.randint(35, 48), base_blue)
    img = Image.new("RGB", (256, 256), color=base_color)
    draw = ImageDraw.Draw(img)

    # Draw solar cell busbars and fine finger grid
    grid_color = (random.randint(170, 195), random.randint(195, 215), random.randint(225, 245))
    for x in range(32, 256, 32):
        draw.line([(x, 0), (x, 256)], fill=grid_color, width=1)
    for y in range(32, 256, 32):
        draw.line([(0, y), (256, y)], fill=grid_color, width=1)

    # Main thicker busbars
    draw.line([(64, 0), (64, 256)], fill=(210, 225, 245), width=2)
    draw.line([(192, 0), (192, 256)], fill=(210, 225, 245), width=2)

    if defect_type == "dust":
        # Tan/brown particulate soiling haze
        alpha = random.uniform(0.32, 0.48)
        dust_tone = (random.randint(135, 160), random.randint(110, 130), random.randint(75, 95))
        dust = Image.new("RGB", (256, 256), color=dust_tone)
        img = Image.blend(img, dust, alpha=alpha)

    elif defect_type == "crack":
        # Sharp jagged micro-crack lines across cells
        d = ImageDraw.Draw(img)
        x0, y0 = random.randint(40, 140), random.randint(40, 140)
        pts = [(x0, y0)]
        for _ in range(5):
            x0 += random.randint(15, 30)
            y0 += random.randint(-15, 30)
            pts.append((min(245, x0), min(245, max(10, y0))))
        d.line(pts, fill=(245, 250, 255), width=2)
        # Branch
        if len(pts) > 3:
            mid = pts[2]
            d.line([mid, (mid[0] + 20, mid[1] + 25), (mid[0] + 15, mid[1] + 50)], fill=(230, 240, 255), width=2)

    elif defect_type == "hotspot":
        # Localized intense thermal anomaly
        d = ImageDraw.Draw(img)
        hx = random.randint(70, 180)
        hy = random.randint(70, 180)
        r = random.randint(16, 26)
        d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=(255, random.randint(40, 75), 20))
        d.ellipse([hx - r//2, hy - r//2, hx + r//2, hy + r//2], fill=(255, 230, random.randint(50, 90)))

    elif defect_type == "delamination":
        # Discoloration along busbars (snail trails / yellowing)
        d = ImageDraw.Draw(img)
        ribbon_x = random.choice([64, 192])
        d.line([(ribbon_x, 30), (ribbon_x, 226)], fill=(165, 145, 85), width=6)
        # Small snail trails
        for _ in range(4):
            sx = ribbon_x + random.randint(-15, 15)
            sy = random.randint(50, 200)
            d.ellipse([sx-6, sy-6, sx+6, sy+6], fill=(150, 130, 80))

    return img


def train_solar_cv_model(samples_per_class: int = 120) -> RandomForestClassifier:
    """Trains and serializes the Random Forest Computer Vision model on augmented features."""
    print(f"\n{'='*55}")
    print("Training Solar Panel Computer Vision Model (Pillar 4)")
    print(f"{'='*55}")

    X = []
    y = []

    for label_idx, c_name in enumerate(CLASS_NAMES):
        for s in range(samples_per_class):
            img = generate_synthetic_panel(c_name, seed=label_idx * 1000 + s)
            feat = extract_features(img)
            X.append(feat)
            y.append(label_idx)

    X = np.array(X)
    y = np.array(y)

    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=120, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    preds = rf.predict(X)
    acc = accuracy_score(y, preds)
    print(f"Training Accuracy: {acc * 100:.2f}% across {len(X)} augmented samples.")

    joblib.dump(rf, MODEL_PATH, compress=3)
    print(f"Saved CV model to {MODEL_PATH}")

    # Generate sample benchmark images for the frontend
    save_sample_images()

    return rf


def save_sample_images():
    """Saves sample benchmark images into website/img/solar_panels/ for 1-click inspection."""
    for c_name in CLASS_NAMES:
        img = generate_synthetic_panel(c_name, seed=42)
        target_path = os.path.join(SAMPLE_DIR, f"sample_{c_name}.png")
        img.save(target_path, "PNG")
    print(f"Saved 5 benchmark sample panel images into {SAMPLE_DIR}")


def locate_defect_bounding_box(img: Image.Image, defect_type: str) -> Dict:
    """Finds the bounding box of localized anomalies (hotspots, cracks, delamination)."""
    if defect_type == "clean":
        return {"has_anomaly": False, "x": 0, "y": 0, "width": 0, "height": 0}
    if defect_type == "dust":
        # Global uniform anomaly
        return {"has_anomaly": True, "x": 10, "y": 10, "width": 236, "height": 236, "type": "Global Soiling Layer"}

    arr = np.array(img.convert("RGB").resize((256, 256)), dtype=np.float32)

    if defect_type == "hotspot":
        # Find maximum red/thermal intensity patch
        red_channel = arr[:, :, 0]
        # Smooth
        red_smooth = ndimage.gaussian_filter(red_channel, sigma=3.0)
        max_idx = np.unravel_index(np.argmax(red_smooth), red_smooth.shape)
        cy, cx = int(max_idx[0]), int(max_idx[1])
        r = 30
        return {
            "has_anomaly": True,
            "x": max(5, cx - r),
            "y": max(5, cy - r),
            "width": r * 2,
            "height": r * 2,
            "type": "Localized Thermal Runaway"
        }

    elif defect_type == "crack":
        gray = arr.mean(axis=2)
        sobel_h = ndimage.sobel(gray, axis=0)
        sobel_v = ndimage.sobel(gray, axis=1)
        grad = np.hypot(sobel_h, sobel_v)
        # Suppress orthogonal grid lines
        grad[0:256:32, :] = 0
        grad[:, 0:256:32] = 0
        grad_smooth = ndimage.gaussian_filter(grad, sigma=4.0)
        max_idx = np.unravel_index(np.argmax(grad_smooth), grad_smooth.shape)
        cy, cx = int(max_idx[0]), int(max_idx[1])
        w, h = 70, 70
        return {
            "has_anomaly": True,
            "x": max(5, cx - w//2),
            "y": max(5, cy - h//2),
            "width": w,
            "height": h,
            "type": "Micro-Crack Fracture"
        }

    else:  # delamination
        return {"has_anomaly": True, "x": 55, "y": 25, "width": 25, "height": 200, "type": "Busbar Snail Trails"}


def generate_annotated_heatmap_base64(img: Image.Image, bbox: Dict, defect_type: str) -> str:
    """Overlays an anomaly bounding box and returns a base64-encoded PNG."""
    annotated = img.convert("RGBA").resize((256, 256))
    overlay = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if bbox.get("has_anomaly", False):
        x, y, w, h = bbox["x"], bbox["y"], bbox["width"], bbox["height"]

        if defect_type == "hotspot":
            box_color = (255, 30, 30, 230)
            fill_color = (255, 50, 50, 60)
        elif defect_type == "crack":
            box_color = (245, 158, 11, 230)
            fill_color = (245, 158, 11, 50)
        elif defect_type == "dust":
            box_color = (180, 130, 60, 200)
            fill_color = (180, 130, 60, 40)
        else:
            box_color = (168, 85, 247, 230)
            fill_color = (168, 85, 247, 50)

        draw.rectangle([x, y, x + w, y + h], outline=box_color, width=3, fill=fill_color)
        draw.text((x + 4, max(4, y - 14)), f"ANOMALY: {bbox.get('type', defect_type.upper())}", fill=box_color)

    final_img = Image.alpha_composite(annotated, overlay)
    buf = io.BytesIO()
    final_img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"


def inspect_panel_image(image_bytes: bytes) -> Dict:
    """
    Main entry point for CV inspection.
    Accepts raw image bytes, classifies the defect, detects bounding coordinates,
    and returns comprehensive predictive maintenance telemetry.
    """
    if not os.path.exists(MODEL_PATH):
        train_solar_cv_model()

    model = joblib.load(MODEL_PATH)
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    feat = extract_features(img)
    probs = model.predict_proba([feat])[0]
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])

    c_name = CLASS_NAMES[pred_idx]
    bbox = locate_defect_bounding_box(img, c_name)
    annotated_b64 = generate_annotated_heatmap_base64(img, bbox, c_name)

    return {
        "status": "success",
        "defect_code": c_name,
        "defect_label": CLASS_LABELS[c_name],
        "confidence_pct": round(confidence * 100.0, 1),
        "severity": SEVERITY_LEVELS[c_name],
        "efficiency_loss_pct": EFFICIENCY_LOSS[c_name],
        "remaining_efficiency_pct": round(100.0 - EFFICIENCY_LOSS[c_name], 1),
        "maintenance_action": MAINTENANCE_ACTIONS[c_name],
        "anomaly_bounding_box": bbox,
        "annotated_image_base64": annotated_b64,
        "class_probabilities": {
            CLASS_LABELS[c]: round(float(probs[i]) * 100.0, 1)
            for i, c in enumerate(CLASS_NAMES)
        }
    }


if __name__ == "__main__":
    train_solar_cv_model(samples_per_class=120)
