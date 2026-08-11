"""
================================================================================
ANPR Project -- Step 6: Live Demo Interface
Run with:  streamlit run demo.py

Accepts a plate image at demo time (file upload OR a path typed in) --
per the assignment's hard requirement, this is NOT limited to pre-selected
images. Shows every pipeline stage: original -> segmentation boxes ->
per-character crops with confidence -> assembled read -> the business
auto-accept/route-to-human decision, driven by the confidence threshold.

Includes a "load a known failure" button so the demo can show a failure ON
PURPOSE (assignment's explicit instruction -- teams that only show
successes get asked to produce a failure live, and it goes worse if you
haven't got one ready).
================================================================================
"""

import json
import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

import segmentation as seg
from pipeline import load_trained_model, read_plate


st.set_page_config(page_title="Meridian ANPR Prototype", layout="wide")


@st.cache_resource
def get_model():
    return load_trained_model()


def draw_segmentation(path, boxes):
    gray = seg._load_gray(path)
    img_color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for (x, y, w, h) in boxes:
        cv2.rectangle(img_color, (x, y), (x + w, y + h), (0, 0, 255), 2)
    return cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)


def run_pipeline_with_stages(path, model, char_set):
    """Same logic as pipeline.read_plate(), but keeps intermediate artifacts
    around for display instead of just the final string."""
    crops, info = seg.segment_plate(path)
    if not crops:
        return {"text": "", "n_segments": 0, "boxes": [], "crops": [],
                "chars": [], "confidences": []}

    import torch
    batch = torch.from_numpy(np.stack(crops)).unsqueeze(1).float()
    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        confidences = probs.max(dim=1).values.tolist()

    chars = [char_set[p] for p in preds.tolist()]
    return {
        "text": "".join(chars), "n_segments": info["n_segments"],
        "boxes": info["boxes"], "crops": crops, "chars": chars,
        "confidences": confidences,
    }


def main():
    st.title("Meridian Access Systems -- Plate Recognition Prototype")
    st.caption(
        "Character classifier trained on a simulated dataset (see Approach "
        "Document, Data section, for why -- real EMNIST was unreachable in "
        "the build environment). Segmentation: Otsu threshold + connected "
        "components. Every number shown here is measured, not asserted."
    )

    model, char_set = get_model()

    with st.sidebar:
        st.header("Trust threshold")
        threshold = st.slider(
            "Auto-accept if EVERY character's confidence is at or above:",
            min_value=0.0, max_value=1.0, value=0.90, step=0.01,
        )
        st.caption(
            "This is the business lever from the Business Note: reads "
            "below threshold get routed to a human instead of auto-billing "
            "the wrong customer."
        )
        st.divider()
        st.header("Load an image")
        uploaded = st.file_uploader("Upload a plate image", type=["png", "jpg", "jpeg"])
        typed_path = st.text_input("...or type a file path")
        st.divider()
        show_failure = st.button("Load a known FAILURE case (on purpose)")
        show_random = st.button("Load a random test-set example")

    # --- Resolve which image to use ---
    image_path = None
    if uploaded is not None:
        image_path = "uploaded_demo_image.png"
        with open(image_path, "wb") as f:
            f.write(uploaded.getbuffer())
    elif typed_path:
        image_path = typed_path
    elif show_failure or show_random:
        try:
            if show_failure:
                records = json.load(open("pipeline_results.json"))["details"]
                candidates = [it for items in records.values() for it in items
                              if it["segmentation_ok"] and not it["plate_correct_overall"]]
                chosen = candidates[np.random.randint(len(candidates))]
                image_path = chosen["path"]
                st.info(f"Loaded a known failure: ground truth = '{chosen['ground_truth']}'")
            else:
                gt = json.load(open("data/plates_ground_truth.json"))
                chosen = gt[np.random.randint(len(gt))]
                image_path = chosen["path"]
        except FileNotFoundError:
            st.error(
                "No sample plates found yet. This button needs the generated "
                "synthetic dataset, which isn't committed to the repo (it's "
                "regenerable, see README). Run:\n\n"
                "```\npython data_simulation.py\npython plate_generator.py\n"
                "python model.py\npython segmentation.py\npython pipeline.py\n```\n\n"
                "...or just upload your own image above, which works right now "
                "with no setup."
            )
            return

    if image_path is None:
        st.info("Upload an image, type a path, or use a sidebar button to begin.")
        return

    result = run_pipeline_with_stages(image_path, model, char_set)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Input image")
        st.image(image_path, use_container_width=True)

    with col2:
        st.subheader("2. Segmentation")
        if result["boxes"]:
            seg_img = draw_segmentation(image_path, result["boxes"])
            st.image(seg_img, use_container_width=True)
            st.caption(f"{result['n_segments']} character region(s) found")
        else:
            st.warning("No characters found -- segmentation failed completely.")

    st.subheader("3. Character-by-character read")
    if result["chars"]:
        cols = st.columns(len(result["chars"]))
        for i, (c, conf, crop) in enumerate(zip(result["chars"], result["confidences"], result["crops"])):
            with cols[i]:
                st.image(crop, width=60, clamp=True)
                color = "green" if conf >= threshold else "red"
                st.markdown(f"<span style='color:{color}; font-size:24px'><b>{c}</b></span>",
                            unsafe_allow_html=True)
                st.caption(f"{conf:.0%}")

    st.subheader("4. Final read & business decision")
    min_conf = min(result["confidences"]) if result["confidences"] else 0
    auto_accept = min_conf >= threshold and len(result["chars"]) > 0

    st.markdown(f"### Predicted plate: `{result['text']}`")
    if auto_accept:
        st.success(
            f"AUTO-ACCEPT -- every character at or above {threshold:.0%} "
            f"confidence (lowest: {min_conf:.0%}). Bill this plate automatically."
        )
    else:
        st.error(
            f"ROUTE TO HUMAN REVIEW -- lowest character confidence "
            f"({min_conf:.0%}) is below the {threshold:.0%} threshold. "
            f"Per the Business Note, this costs a review, NOT a wrong bill."
        )

    # If we know the ground truth (synthetic test images), show it for
    # transparency -- this is exactly the "don't overclaim" discipline.
    try:
        gt_records = json.load(open("data/plates_ground_truth.json"))
        match = next((r for r in gt_records if r["path"] == image_path), None)
        if match:
            correct = match["text"] == result["text"]
            st.caption(
                f"Ground truth (known because this is a synthetic test image): "
                f"'{match['text']}'  -- {'CORRECT' if correct else 'INCORRECT'} read"
            )
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main()
