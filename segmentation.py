"""
================================================================================
ANPR Project -- Step 4b: Segmentation
Image (full plate) in, ordered character crops out.

Method: Otsu threshold -> connected components -> filter out the plate
border/noise -> sort left-to-right -> crop, pad, resize each character to
28x28 to match the classifier's expected input.

CRITICAL -- PREPROCESSING MUST MATCH TRAINING (assignment's explicit warning,
Section 4, "the single most common cause of '57% validation accuracy,
unusable on real images'"):
  1. POLARITY: training data (data_simulation.py) renders characters as
     WHITE glyph on BLACK background (fill=255 on a canvas of 0). Real plate
     photos are the opposite -- dark characters on a light plate. We invert
     during thresholding specifically so the model never has to see a
     polarity it wasn't trained on.
  2. FRAMING: training glyphs are bbox-centered in a square canvas with the
     glyph occupying roughly 75% of the canvas before the final resize to
     28x28 (see data_simulation.py's `_render_glyph`, size ~ 0.75*canvas).
     `crop_and_prepare()` below reproduces that same framing ratio for
     segmented crops, not just "resize whatever box we found."

SEGMENTATION vs. RECOGNITION ERRORS are tracked separately from the start
(assignment's explicit instruction): this module reports segmentation success
(did we get the right NUMBER of characters?) on its own, before any character
is ever handed to the classifier.
================================================================================
"""

import json
import numpy as np
import cv2
from PIL import Image


def _load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray


def crop_and_prepare(gray_inv, bbox, canvas=64, out_size=28, glyph_fraction=0.75):
    """Crop a single character's bounding box out of the (already inverted,
    white-glyph-on-black) plate image, and re-frame it to match the training
    data's canvas/glyph-fraction convention exactly."""
    x, y, w, h = bbox
    crop = gray_inv[y:y + h, x:x + w]

    # Scale the crop so its LONGER side occupies `glyph_fraction` of the
    # square canvas -- same ratio used when we rendered training glyphs.
    scale = (canvas * glyph_fraction) / max(w, h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    out = np.zeros((canvas, canvas), dtype=np.uint8)
    off_x, off_y = (canvas - new_w) // 2, (canvas - new_h) // 2
    out[off_y:off_y + new_h, off_x:off_x + new_w] = resized

    out = cv2.resize(out, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return (out.astype(np.float32) / 255.0)


def segment_plate(path, min_area_frac=0.003, max_dim_frac=0.85, min_h_over_w=0.35):
    """Returns (char_crops, debug_info).
    char_crops: list of (28,28) float32 arrays in [0,1], left-to-right order,
    in the SAME white-on-black polarity the classifier was trained on.
    """
    gray = _load_gray(path)
    H, W = gray.shape

    # Otsu threshold, INVERTED: characters (dark on light plate) become the
    # white foreground, matching training-data polarity.
    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_inv, connectivity=8)

    min_area = min_area_frac * H * W
    boxes = []
    for i in range(1, n_labels):  # label 0 is background
        x, y, w, h, area = stats[i]
        # Filter 1: too small -> noise/speckle.
        if area < min_area:
            continue
        # Filter 2: spans almost the full width or height -> this is the
        # plate's border rectangle, not a character. A single character
        # should never be nearly as wide/tall as the whole plate.
        if w > max_dim_frac * W or h > max_dim_frac * H:
            continue
        # Filter 3 (added after inspecting a real failure -- see
        # figures/segmentation_examples.png): under rotation, the plate's
        # border line breaks into elongated fragments that are short-and-wide
        # rather than tall like a character. Every character in our font set
        # is at least as tall as it is wide (h/w >= ~0.35 even for '1'), so a
        # fragment far below that ratio is a border sliver, not a character.
        if h / max(w, 1) < min_h_over_w:
            continue
        # Filter 4 (added after inspecting the remaining off-by-one cases):
        # a corner/edge sliver of the rotated border can be tall-and-thin
        # enough to pass Filter 3 too (e.g. h/w=6.6). What still gives it
        # away is that it touches the true image boundary (y=0 or x=W-1,
        # etc.) -- every character in this dataset is drawn with a safety
        # margin from the image edge, rotation included, so nothing that
        # touches the outer boundary pixel is ever a real character.
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue
        boxes.append((x, y, w, h))

    # Sort left-to-right by the box's x-coordinate -- this recovers reading
    # order, which matters as much as recognizing each character correctly.
    boxes.sort(key=lambda b: b[0])

    crops = [crop_and_prepare(binary_inv, b) for b in boxes]
    debug_info = {"n_segments": len(crops), "boxes": boxes, "image_shape": (H, W)}
    return crops, debug_info


def evaluate_segmentation(ground_truth_path="data/plates_ground_truth.json"):
    """Segmentation success = the number of crops produced equals the
    number of characters in the ground truth. This is checked BEFORE any
    character is recognized -- a wrong-count plate can never be read
    correctly regardless of classifier quality, so it's counted as its own
    failure mode (assignment's explicit instruction)."""
    records = json.load(open(ground_truth_path))
    results = {"clean": [], "medium": [], "poor": []}

    for r in records:
        crops, info = segment_plate(r["path"])
        success = (info["n_segments"] == len(r["text"]))
        results[r["quality"]].append({
            "path": r["path"], "ground_truth": r["text"],
            "n_expected": len(r["text"]), "n_found": info["n_segments"],
            "success": success,
        })

    print("Segmentation success rate by image quality:")
    summary = {}
    for quality, items in results.items():
        rate = np.mean([it["success"] for it in items])
        summary[quality] = rate
        print(f"  {quality:8s}: {rate:.1%}  (n={len(items)})")
    return results, summary


if __name__ == "__main__":
    results, summary = evaluate_segmentation()
    with open("segmentation_results.json", "w") as f:
        json.dump({"summary": summary, "details": results}, f, indent=2)
    print("\nSaved segmentation_results.json")

    # Show a few failures for the report's failure-mode discussion.
    print("\nExample segmentation failures (for the Results Summary's failure-mode section):")
    shown = 0
    for quality, items in results.items():
        for it in items:
            if not it["success"] and shown < 5:
                print(f"  [{quality}] '{it['ground_truth']}' ({it['n_expected']} chars) "
                      f"-> segmented into {it['n_found']} pieces  ({it['path']})")
                shown += 1
