"""
================================================================================
ANPR Project -- Step 5: Integration
Full pipeline: plate image in -> predicted plate text out.

Wires segmentation.py (image -> ordered character crops) directly into
model.py's trained CharCNN (crop -> predicted character), with NO additional
preprocessing in between -- segmentation.py's crop_and_prepare() already
outputs exactly the (28,28) float32, white-on-black-polarity array format
the model was trained on. This is the "preprocessing must match" discipline
from Step 4, now proven end to end rather than just asserted.

METRICS (segmentation and recognition errors counted separately, per the
assignment's explicit instruction -- a plate segmented into the wrong number
of pieces is a DIFFERENT bug from a correctly-segmented character being
misread, and conflating them hides which part of the system to fix):

  1. segmentation_success_rate       -- did we get the right character COUNT?
  2. char_accuracy_given_segmented    -- among correctly-segmented plates,
                                        per-character recognition accuracy
  3. plate_accuracy_given_segmented   -- among correctly-segmented plates,
                                        fraction read PERFECTLY end to end
  4. overall_plate_accuracy           -- fraction of ALL plates (including
                                        segmentation failures) read perfectly
                                        -- the real-world "how often does the
                                        system just work" number
================================================================================
"""

import json
import numpy as np
import torch

import segmentation as seg
from model import CharCNN


def load_trained_model(weights_path="model_weights.pt", meta_path="model_meta.json"):
    with open(meta_path) as f:
        meta = json.load(f)
    char_set = meta["char_set"]
    model = CharCNN(len(char_set))
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    return model, char_set


def read_plate(path, model, char_set):
    """Full pipeline for one image: returns (predicted_text, n_segments,
    per_char_confidence)."""
    crops, info = seg.segment_plate(path)
    if not crops:
        return "", 0, []

    batch = torch.from_numpy(np.stack(crops)).unsqueeze(1).float()  # (N,1,28,28)
    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        confidences = probs.max(dim=1).values

    text = "".join(char_set[p] for p in preds.tolist())
    return text, len(crops), confidences.tolist()


def evaluate_pipeline(ground_truth_path="data/plates_ground_truth.json"):
    model, char_set = load_trained_model()
    records = json.load(open(ground_truth_path))

    by_quality = {"clean": [], "medium": [], "poor": []}

    for r in records:
        pred_text, n_found, confidences = read_plate(r["path"], model, char_set)
        gt = r["text"]
        seg_ok = (n_found == len(gt))

        char_correct, char_total = 0, 0
        if seg_ok:
            char_total = len(gt)
            char_correct = sum(p == g for p, g in zip(pred_text, gt))

        plate_correct_overall = (pred_text == gt)  # counts seg failures as wrong, correctly

        by_quality[r["quality"]].append({
            "path": r["path"], "ground_truth": gt, "predicted": pred_text,
            "n_expected": len(gt), "n_found": n_found, "segmentation_ok": seg_ok,
            "char_correct": char_correct, "char_total": char_total,
            "plate_correct_overall": plate_correct_overall,
            "min_confidence": min(confidences) if confidences else None,
        })

    print(f"{'Quality':8s} | {'SegSuccess':>10s} | {'CharAcc(seg-ok)':>16s} | "
          f"{'PlateAcc(seg-ok)':>17s} | {'OverallPlateAcc':>16s}")
    summary = {}
    for quality, items in by_quality.items():
        seg_success = np.mean([it["segmentation_ok"] for it in items])
        seg_ok_items = [it for it in items if it["segmentation_ok"]]

        if seg_ok_items:
            char_acc = (sum(it["char_correct"] for it in seg_ok_items) /
                        sum(it["char_total"] for it in seg_ok_items))
            plate_acc_seg_ok = np.mean([it["ground_truth"] == it["predicted"] for it in seg_ok_items])
        else:
            char_acc, plate_acc_seg_ok = float("nan"), float("nan")

        overall_plate_acc = np.mean([it["plate_correct_overall"] for it in items])

        summary[quality] = {
            "segmentation_success_rate": seg_success,
            "char_accuracy_given_segmented": char_acc,
            "plate_accuracy_given_segmented": plate_acc_seg_ok,
            "overall_plate_accuracy": overall_plate_acc,
            "n": len(items),
        }
        print(f"{quality:8s} | {seg_success:10.1%} | {char_acc:16.1%} | "
              f"{plate_acc_seg_ok:17.1%} | {overall_plate_acc:16.1%}")

    return by_quality, summary


if __name__ == "__main__":
    by_quality, summary = evaluate_pipeline()

    with open("pipeline_results.json", "w") as f:
        json.dump({"summary": summary, "details": by_quality}, f, indent=2)
    print("\nSaved pipeline_results.json")

    print("\n--- Example reads (for the demo / results summary) ---")
    for quality, items in by_quality.items():
        ex = items[0]
        print(f"[{quality}] ground truth='{ex['ground_truth']}' -> "
              f"predicted='{ex['predicted']}' (seg_ok={ex['segmentation_ok']})")

    print("\n--- Example plate-level FAILURES where segmentation succeeded ---")
    print("(these are pure recognition errors, isolated from segmentation)")
    shown = 0
    for quality, items in by_quality.items():
        for it in items:
            if it["segmentation_ok"] and not it["plate_correct_overall"] and shown < 5:
                print(f"  [{quality}] '{it['ground_truth']}' -> '{it['predicted']}'  "
                      f"(min char confidence: {it['min_confidence']:.2f})")
                shown += 1
