import cv2
import numpy as np
from PIL import Image
import importlib
import warnings
import os


# -------------------------------
# Load Model
# -------------------------------
def load_model(weights_path):
    module = importlib.import_module("rfdetr")
    model = module.RFDETRSegLarge(pretrain_weights=str(weights_path))

    # optional optimization
    if hasattr(model, "optimize_for_inference"):
        model.optimize_for_inference()

    return model


# -------------------------------
# Union masks (important)
# -------------------------------
def union_masks(masks):
    masks = np.asarray(masks) > 0

    if masks.ndim == 2:
        return masks

    if masks.ndim == 3:
        return np.any(masks, axis=0)

    raise ValueError("Invalid mask shape")


# -------------------------------
# Main function (THIS YOU NEED)
# -------------------------------
def get_waste_mask(model, image_path, threshold=0.35):
    image = Image.open(image_path).convert("RGB")
    original_w, original_h = image.size

    # Prevent huge-memory crash on very high-resolution images.
    max_side = 1280
    scale = min(1.0, max_side / max(original_w, original_h))
    if scale < 1.0:
        new_size = (int(original_w * scale), int(original_h * scale))
        image = image.resize(new_size, Image.BILINEAR)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        detections = model.predict(image, threshold=threshold)

    # no detection case
    if not hasattr(detections, "mask") or detections.mask is None:
        return None

    masks = np.asarray(detections.mask)

    if masks.size == 0:
        return None

    # merge all masks
    waste_mask = union_masks(masks)

    waste_mask = waste_mask.astype(np.uint8)

    # Bring mask back to original image size.
    if scale < 1.0:
        waste_mask = cv2.resize(
            waste_mask,
            (original_w, original_h),
            interpolation=cv2.INTER_NEAREST,
        )

    return waste_mask


# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    # paths
    WEIGHTS = "WTE_Large_New_weights.pt"
    IMG1 = "EC007_CAM81_2025_329_6_EC007_C81_T20251125-061509-168149_E999999.jpg"
    IMG2 = "EC007_CAM81_2025_349_0_EC007_C81_T20251215-001227-432247_E999999.jpg"

    out_dir = "outputs"
    os.makedirs(out_dir, exist_ok=True)

    print("Loading model...", flush=True)
    model = load_model(WEIGHTS)

    print("Generating masks...", flush=True)
    print("Running IMG1 mask...", flush=True)
    mask1 = get_waste_mask(model, IMG1)
    print("IMG1 mask done.", flush=True)

    print("Running IMG2 mask...", flush=True)
    mask2 = get_waste_mask(model, IMG2)
    print("IMG2 mask done.", flush=True)

    if mask1 is None or mask2 is None:
        print("No mask detected in one of the images", flush=True)
        raise SystemExit(1)

    # resize (important)
    mask2 = cv2.resize(
        mask2,
        (mask1.shape[1], mask1.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )

    print("Mask shapes:", mask1.shape, mask2.shape, flush=True)

    # detection difference
    change = (mask1 != mask2).astype(np.uint8)
    change_pixels = int(np.sum(change))
    print("Total change pixels:", change_pixels, flush=True)

    # Save results so you can verify even if GUI windows don't appear.
    cv2.imwrite(os.path.join(out_dir, "mask1.png"), mask1 * 255)
    cv2.imwrite(os.path.join(out_dir, "mask2.png"), mask2 * 255)
    cv2.imwrite(os.path.join(out_dir, "change.png"), change * 255)
    print(f"Saved: {out_dir}/mask1.png, {out_dir}/mask2.png, {out_dir}/change.png", flush=True)