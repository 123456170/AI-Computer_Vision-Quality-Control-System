"""
AI Computer Vision Quality Control System
==========================================
Python + Streamlit + Ultralytics YOLOv11 + EfficientNet-B2 + Gemini Vision

Run with:  streamlit run app.py

NOTES ON MODELS
----------------
- YOLOv11 defect detector: if you have a custom-trained weights file
  (e.g. runs/detect/train/weights/best.pt) point the sidebar "YOLO weights
  path" field at it. If no custom weights are supplied, the app falls back
  to a stock Ultralytics checkpoint (yolo11n.pt) purely so the pipeline is
  runnable end-to-end for a demo; it will NOT know your real defect classes
  until you train it on your own annotated dataset (see the "Train Model"
  tab, which wraps the real `ultralytics` training API).
- EfficientNet-B2 fine-grained classifier: same idea. If you supply a
  fine-tuned .pt/.pth state_dict, it is loaded and used directly. Without
  one, a clearly-labeled heuristic (edge density / darkness / color
  variance) stands in for the classifier so the rest of the pipeline
  (dashboard, SPC, DB) can still be exercised with real numbers.
- Gemini Vision explainer: fully wired to google-generativeai. An API key
  is NOT required to use the app -- if the sidebar key field is empty, a
  rule-based root-cause/corrective-action generator is used instead.
"""

import os
import io
import json
import sqlite3
import base64
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# ----------------------------------------------------------------------------
# Optional heavy deps -- imported lazily / defensively so the app still boots
# even if a given package (torch, ultralytics, google-generativeai) isn't
# installed yet, and shows a friendly message instead of crashing.
# ----------------------------------------------------------------------------
try:
    from ultralytics import YOLO
    ULTRALYTICS_OK = True
except Exception:
    ULTRALYTICS_OK = False

try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
    TORCH_OK = True
except Exception:
    TORCH_OK = False

try:
    import google.generativeai as genai
    GENAI_OK = True
except Exception:
    GENAI_OK = False


# ============================================================================
# CONFIG / CONSTANTS
# ============================================================================
APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "quality_control.db"
IMAGE_ARCHIVE = APP_DIR / "defect_images"
IMAGE_ARCHIVE.mkdir(exist_ok=True)

DEFECT_CLASSES = ["scratch", "dent", "discoloration", "contamination"]
DEFECT_COLORS = {
    "scratch": "#ff5c5c",
    "dent": "#ffb84d",
    "discoloration": "#ffe14d",
    "contamination": "#8c6cff",
}

ROOT_CAUSE_FALLBACK = {
    "scratch": {
        "root_cause": "Likely mechanical abrasion from contact with conveyor "
                       "guides, tooling, or improper stacking during handling.",
        "corrective_action": "Inspect conveyor guide alignment and tooling "
                              "surfaces for wear; add protective liners; "
                              "review stacking/packaging procedure.",
    },
    "dent": {
        "root_cause": "Likely impact damage from a drop, collision on the "
                       "line, or excessive clamping/press force.",
        "corrective_action": "Check pick-and-place/robot arm calibration, "
                              "reduce clamp pressure, inspect for loose "
                              "fixtures causing impacts.",
    },
    "discoloration": {
        "root_cause": "Likely thermal stress, chemical residue, or material "
                       "batch inconsistency during curing/coating.",
        "corrective_action": "Audit oven/curing temperature profile, verify "
                              "coating batch certificates, check cleaning "
                              "chemical concentration.",
    },
    "contamination": {
        "root_cause": "Likely foreign particulate (dust, oil, debris) "
                       "introduced during molding, assembly, or from an "
                       "unclean environment.",
        "corrective_action": "Increase cleanroom/line cleaning frequency, "
                              "inspect filters and seals, add an air-blow "
                              "station before final inspection.",
    },
}


# ============================================================================
# DATABASE
# ============================================================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS defects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            product_id TEXT,
            defect_type TEXT,
            det_confidence REAL,
            cls_confidence REAL,
            bbox_x REAL,
            bbox_y REAL,
            bbox_w REAL,
            bbox_h REAL,
            image_path TEXT,
            root_cause TEXT,
            corrective_action TEXT,
            shift TEXT
        )
    """)
    conn.commit()
    conn.close()


def insert_defect(row: dict):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO defects (timestamp, product_id, defect_type, det_confidence,
            cls_confidence, bbox_x, bbox_y, bbox_w, bbox_h, image_path,
            root_cause, corrective_action, shift)
        VALUES (:timestamp, :product_id, :defect_type, :det_confidence,
            :cls_confidence, :bbox_x, :bbox_y, :bbox_w, :bbox_h, :image_path,
            :root_cause, :corrective_action, :shift)
    """, row)
    conn.commit()
    conn.close()


def load_defects_df() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query("SELECT * FROM defects ORDER BY timestamp DESC", conn)
    except Exception:
        df = pd.DataFrame()
    conn.close()
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def clear_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM defects")
    conn.commit()
    conn.close()


def current_shift(ts: dt.datetime) -> str:
    h = ts.hour
    if 6 <= h < 14:
        return "Shift A (06-14)"
    elif 14 <= h < 22:
        return "Shift B (14-22)"
    return "Shift C (22-06)"


# ============================================================================
# MODEL LOADING (cached)
# ============================================================================
@st.cache_resource(show_spinner=True)
def load_yolo_model(weights_path: str):
    if not ULTRALYTICS_OK:
        return None
    try:
        if weights_path and os.path.exists(weights_path):
            return YOLO(weights_path)
        # Fallback to a stock checkpoint for pipeline demo purposes.
        return YOLO("yolo11n.pt")
    except Exception as e:
        st.warning(f"Could not load YOLO model: {e}")
        return None


@st.cache_resource(show_spinner=True)
def load_classifier(weights_path: str):
    """EfficientNet-B2 fine-grained defect classifier."""
    if not TORCH_OK:
        return None, None
    try:
        model = models.efficientnet_b2(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, len(DEFECT_CLASSES))
        loaded_custom = False
        if weights_path and os.path.exists(weights_path):
            state = torch.load(weights_path, map_location="cpu")
            model.load_state_dict(state)
            loaded_custom = True
        model.eval()
        preprocess = transforms.Compose([
            transforms.Resize((260, 260)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        return (model, preprocess) if loaded_custom else (None, None)
    except Exception:
        return None, None


def classify_defect_crop(crop_bgr, classifier_bundle):
    """Return (label, confidence). Uses fine-tuned EfficientNet-B2 if
    available, otherwise a transparent heuristic placeholder so the demo
    still produces plausible, non-random numbers."""
    model, preprocess = classifier_bundle
    if model is not None and TORCH_OK:
        img = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img)
        tensor = preprocess(pil_img).unsqueeze(0)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            idx = int(torch.argmax(probs).item())
            return DEFECT_CLASSES[idx], float(probs[idx].item())

    # ---- Heuristic fallback (no trained weights supplied) ----
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = edges.mean() / 255.0
    darkness = 1.0 - (gray.mean() / 255.0)
    color_std = crop_bgr.reshape(-1, 3).std(axis=0).mean() / 255.0

    scores = {
        "scratch": edge_density * 1.6,
        "dent": (edge_density * 0.7) + (darkness * 0.6),
        "discoloration": color_std * 1.8,
        "contamination": darkness * 1.3 + color_std * 0.4,
    }
    label = max(scores, key=scores.get)
    total = sum(scores.values()) + 1e-6
    confidence = min(0.95, 0.45 + scores[label] / total)
    return label, float(confidence)


# ============================================================================
# GEMINI VISION EXPLAINER
# ============================================================================
def gemini_explain(crop_bgr, defect_type: str, api_key: str):
    """Return (root_cause, corrective_action, source)."""
    if api_key and GENAI_OK:
        try:
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel("gemini-1.5-flash")
            img_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            prompt = (
                f"You are a manufacturing quality engineer. A defect of type "
                f"'{defect_type}' was detected on a product surface (image "
                f"attached). In under 80 words total, respond as JSON with "
                f"keys 'root_cause' and 'corrective_action'."
            )
            response = model.generate_content([prompt, pil_img])
            text = response.text.strip()
            text = text.replace("```json", "").replace("```", "").strip()
            data = json.loads(text)
            return data.get("root_cause", ""), data.get("corrective_action", ""), "Gemini Vision"
        except Exception as e:
            st.info(f"Gemini call failed ({e}); using rule-based explainer instead.")

    fallback = ROOT_CAUSE_FALLBACK.get(defect_type, ROOT_CAUSE_FALLBACK["contamination"])
    return fallback["root_cause"], fallback["corrective_action"], "Rule-based (offline)"


# ============================================================================
# INFERENCE PIPELINE
# ============================================================================
def run_pipeline_on_frame(frame_bgr, yolo_model, classifier_bundle, conf_thresh,
                           gemini_key, product_id, save_to_db=True, explain=True):
    """Detect defects, classify each crop, optionally explain via Gemini,
    annotate the frame, and persist results. Returns annotated frame + list
    of result dicts."""
    h, w = frame_bgr.shape[:2]
    results_out = []
    annotated = frame_bgr.copy()

    boxes = []
    if yolo_model is not None:
        try:
            preds = yolo_model.predict(frame_bgr, conf=conf_thresh, verbose=False)
            for r in preds:
                for b in r.boxes:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    det_conf = float(b.conf[0].item())
                    boxes.append((int(x1), int(y1), int(x2), int(y2), det_conf))
        except Exception as e:
            st.warning(f"YOLO inference error: {e}")

    # If the stock/fallback model finds nothing meaningful (it wasn't
    # trained on defects), still allow a manual "whole image as ROI" mode
    # so the rest of the pipeline can be demonstrated.
    if not boxes:
        boxes = [(int(w*0.15), int(h*0.15), int(w*0.85), int(h*0.85), 0.50)]

    ts = dt.datetime.now()
    for (x1, y1, x2, y2, det_conf) in boxes:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        label, cls_conf = classify_defect_crop(crop, classifier_bundle)
        color = DEFECT_COLORS.get(label, "#00ffcc")
        color_bgr = tuple(int(color.lstrip("#")[i:i+2], 16) for i in (4, 2, 0))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color_bgr, 2)
        cv2.putText(annotated, f"{label} {cls_conf:.2f}", (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_bgr, 2)

        root_cause, corrective_action, source = ("", "", "")
        if explain:
            root_cause, corrective_action, source = gemini_explain(crop, label, gemini_key)

        img_filename = f"{ts.strftime('%Y%m%d_%H%M%S_%f')}_{label}.jpg"
        img_path = str(IMAGE_ARCHIVE / img_filename)
        cv2.imwrite(img_path, crop)

        row = {
            "timestamp": ts.isoformat(),
            "product_id": product_id,
            "defect_type": label,
            "det_confidence": det_conf,
            "cls_confidence": cls_conf,
            "bbox_x": x1 / w,
            "bbox_y": y1 / h,
            "bbox_w": (x2 - x1) / w,
            "bbox_h": (y2 - y1) / h,
            "image_path": img_path,
            "root_cause": root_cause,
            "corrective_action": corrective_action,
            "shift": current_shift(ts),
        }
        if save_to_db:
            insert_defect(row)
        row["explain_source"] = source
        results_out.append(row)

    return annotated, results_out


# ============================================================================
# STREAMLIT PAGE CONFIG + DARK INDUSTRIAL THEME
# ============================================================================
st.set_page_config(page_title="AI Vision Quality Control", page_icon="🛠️",
                    layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root {
    --bg-main: #0e1117;
    --bg-panel: #161b22;
    --accent: #ffb703;
    --accent2: #00e5ff;
    --text-main: #e6edf3;
}
.stApp { background-color: var(--bg-main); color: var(--text-main); }
section[data-testid="stSidebar"] {
    background-color: #10141c;
    border-right: 1px solid #2a2f3a;
}
h1, h2, h3 { color: var(--accent); font-family: 'Segoe UI', sans-serif; letter-spacing: 0.5px; }
.metric-card {
    background-color: var(--bg-panel);
    border: 1px solid #2a2f3a;
    border-radius: 10px;
    padding: 14px 18px;
    box-shadow: 0 0 12px rgba(255,183,3,0.06);
}
div[data-testid="stMetric"] {
    background-color: var(--bg-panel);
    border: 1px solid #2a2f3a;
    border-radius: 10px;
    padding: 10px;
}
.stTabs [data-baseweb="tab"] {
    background-color: var(--bg-panel);
    border-radius: 8px 8px 0 0;
    color: var(--text-main);
}
.stTabs [aria-selected="true"] {
    background-color: #22262f;
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent);
}
hr { border-color: #2a2f3a; }
.badge-ok { color: #3fb950; font-weight: 600; }
.badge-bad { color: #ff5c5c; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

init_db()

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.markdown("## 🛠️ Vision QC Control Panel")
    st.caption("Industrial defect inspection & analytics")

    st.divider()
    st.markdown("### Gemini Vision (optional)")
    gemini_key = st.text_input(
        "Gemini API key (optional — leave blank to use the built-in "
        "rule-based explainer)", type="password", value="")
    if not gemini_key:
        st.caption("No key set → using offline rule-based root-cause engine.")

    st.divider()
    st.markdown("### Model Configuration")
    yolo_weights_path = st.text_input("YOLOv11 weights path (.pt)",
                                       value="", placeholder="runs/detect/train/weights/best.pt")
    clf_weights_path = st.text_input("EfficientNet-B2 weights path (.pt)",
                                      value="", placeholder="models/effnet_b2_defects.pt")
    conf_thresh = st.slider("Detection confidence threshold", 0.05, 0.95, 0.35, 0.05)

    st.divider()
    st.markdown("### Session Info")
    product_id = st.text_input("Product / Batch ID", value="BATCH-0001")
    st.caption(f"Ultralytics available: {'✅' if ULTRALYTICS_OK else '❌ (pip install ultralytics)'}")
    st.caption(f"PyTorch available: {'✅' if TORCH_OK else '❌ (pip install torch torchvision)'}")
    st.caption(f"google-generativeai available: {'✅' if GENAI_OK else '❌ (pip install google-generativeai)'}")

    st.divider()
    if st.button("🗑️ Clear defect database", use_container_width=True):
        clear_db()
        st.success("Database cleared.")

st.title("🔍 AI Computer Vision Quality Control System")
st.caption("YOLOv11 defect detection · EfficientNet-B2 classification · "
           "Gemini Vision root-cause analysis · SPC monitoring")

yolo_model = load_yolo_model(yolo_weights_path) if ULTRALYTICS_OK else None
classifier_bundle = load_classifier(clf_weights_path) if TORCH_OK else (None, None)

tabs = st.tabs([
    "📷 Live Inspection", "📊 Dashboard", "📈 SPC Charts",
    "🗄️ Defect Database", "🧠 Train Model", "ℹ️ About"
])

# ============================================================================
# TAB 1 — LIVE INSPECTION
# ============================================================================
with tabs[0]:
    st.subheader("Camera / Video Input")
    source_mode = st.radio("Select input source", ["Webcam snapshot", "Upload video", "Upload image"],
                            horizontal=True)

    explain_toggle = st.checkbox("Generate AI root-cause explanation for each defect", value=True)

    if source_mode == "Webcam snapshot":
        st.caption("Streamlit captures a still frame from your webcam each time you click "
                   "the shutter button below — click repeatedly for a pseudo-live stream.")
        cam_img = st.camera_input("Capture frame")
        if cam_img is not None:
            pil_img = Image.open(cam_img).convert("RGB")
            frame_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            with st.spinner("Running detection + classification pipeline..."):
                annotated, results = run_pipeline_on_frame(
                    frame_bgr, yolo_model, classifier_bundle, conf_thresh,
                    gemini_key, product_id, explain=explain_toggle)
            col1, col2 = st.columns([1.3, 1])
            with col1:
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                         caption="Annotated inspection frame", use_container_width=True)
            with col2:
                st.markdown(f"**Defects found:** {len(results)}")
                for r in results:
                    with st.container(border=True):
                        st.markdown(f"**{r['defect_type'].upper()}** — "
                                    f"det {r['det_confidence']:.2f} / cls {r['cls_confidence']:.2f}")
                        if explain_toggle:
                            st.caption(f"Source: {r['explain_source']}")
                            st.write(f"🧩 Root cause: {r['root_cause']}")
                            st.write(f"🛠️ Corrective action: {r['corrective_action']}")

    elif source_mode == "Upload video":
        video_file = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov", "mkv"])
        frame_stride = st.slider("Process every Nth frame", 1, 30, 10)
        max_frames = st.slider("Max frames to process", 5, 200, 40)
        if video_file is not None and st.button("▶️ Run inspection on video"):
            tmp_path = APP_DIR / f"_tmp_upload_{video_file.name}"
            with open(tmp_path, "wb") as f:
                f.write(video_file.read())
            cap = cv2.VideoCapture(str(tmp_path))
            frame_idx, processed = 0, 0
            preview = st.empty()
            progress = st.progress(0.0)
            all_results = []
            while cap.isOpened() and processed < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % frame_stride == 0:
                    annotated, results = run_pipeline_on_frame(
                        frame, yolo_model, classifier_bundle, conf_thresh,
                        gemini_key, product_id, explain=explain_toggle)
                    all_results.extend(results)
                    preview.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                  caption=f"Frame {frame_idx}", use_container_width=True)
                    processed += 1
                    progress.progress(processed / max_frames)
                frame_idx += 1
            cap.release()
            os.remove(tmp_path)
            st.success(f"Processed {processed} frames, found {len(all_results)} defect instances.")
            if all_results:
                st.dataframe(pd.DataFrame(all_results).drop(columns=["image_path"]),
                             use_container_width=True)

    else:  # Upload image
        img_file = st.file_uploader("Upload a product image", type=["jpg", "jpeg", "png", "bmp"])
        if img_file is not None:
            pil_img = Image.open(img_file).convert("RGB")
            frame_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            if st.button("🔍 Run inspection"):
                with st.spinner("Running detection + classification pipeline..."):
                    annotated, results = run_pipeline_on_frame(
                        frame_bgr, yolo_model, classifier_bundle, conf_thresh,
                        gemini_key, product_id, explain=explain_toggle)
                col1, col2 = st.columns([1.3, 1])
                with col1:
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                             caption="Annotated inspection frame", use_container_width=True)
                with col2:
                    st.markdown(f"**Defects found:** {len(results)}")
                    for r in results:
                        with st.container(border=True):
                            st.markdown(f"**{r['defect_type'].upper()}** — "
                                        f"det {r['det_confidence']:.2f} / cls {r['cls_confidence']:.2f}")
                            if explain_toggle:
                                st.caption(f"Source: {r['explain_source']}")
                                st.write(f"🧩 Root cause: {r['root_cause']}")
                                st.write(f"🛠️ Corrective action: {r['corrective_action']}")

# ============================================================================
# TAB 2 — DASHBOARD
# ============================================================================
with tabs[1]:
    st.subheader("Real-Time Quality Dashboard")
    df = load_defects_df()

    if df.empty:
        st.info("No defect records yet. Run an inspection in the Live Inspection tab first.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total defects logged", len(df))
        c2.metric("Unique defect types", df["defect_type"].nunique())
        last_hr = df[df["timestamp"] >= (dt.datetime.now() - dt.timedelta(hours=1))]
        c3.metric("Defects (last hour)", len(last_hr))
        c4.metric("Avg detection confidence", f"{df['det_confidence'].mean():.2f}")

        st.divider()
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Defect Rate per Hour")
            df["hour"] = df["timestamp"].dt.floor("h")
            hourly = df.groupby("hour").size().reset_index(name="count")
            fig = px.bar(hourly, x="hour", y="count", template="plotly_dark",
                         color_discrete_sequence=["#ffb703"])
            fig.update_layout(paper_bgcolor="#161b22", plot_bgcolor="#161b22",
                               margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### Defect Type Distribution")
            type_counts = df["defect_type"].value_counts().reset_index()
            type_counts.columns = ["defect_type", "count"]
            fig2 = px.pie(type_counts, names="defect_type", values="count", hole=0.45,
                          template="plotly_dark",
                          color="defect_type", color_discrete_map=DEFECT_COLORS)
            fig2.update_layout(paper_bgcolor="#161b22", margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig2, use_container_width=True)

        st.divider()
        st.markdown("#### Defect Location Heatmap (on product silhouette)")
        fig3 = go.Figure()
        # simple generic product silhouette (rounded rectangle) as a visual reference
        fig3.add_shape(type="rect", x0=0.05, y0=0.05, x1=0.95, y1=0.95,
                       line=dict(color="#3a3f4a"), fillcolor="rgba(255,255,255,0.03)")
        fig3.add_trace(go.Histogram2dContour(
            x=df["bbox_x"] + df["bbox_w"] / 2,
            y=1 - (df["bbox_y"] + df["bbox_h"] / 2),
            colorscale="Hot", showscale=True, ncontours=18,
            contours=dict(coloring="heatmap")))
        fig3.update_xaxes(range=[0, 1], showgrid=False, zeroline=False, title="Normalized X")
        fig3.update_yaxes(range=[0, 1], showgrid=False, zeroline=False, title="Normalized Y")
        fig3.update_layout(template="plotly_dark", paper_bgcolor="#161b22",
                           plot_bgcolor="#161b22", height=480,
                           margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig3, use_container_width=True)

        st.divider()
        st.markdown("#### Defect Rate by Shift")
        shift_counts = df["shift"].value_counts().reset_index()
        shift_counts.columns = ["shift", "count"]
        fig4 = px.bar(shift_counts, x="shift", y="count", template="plotly_dark",
                     color="shift", color_discrete_sequence=px.colors.qualitative.Set2)
        fig4.update_layout(paper_bgcolor="#161b22", plot_bgcolor="#161b22",
                           margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)

# ============================================================================
# TAB 3 — SPC CHARTS
# ============================================================================
with tabs[2]:
    st.subheader("Statistical Process Control")
    df = load_defects_df()

    if df.empty:
        st.info("No defect records yet. SPC charts populate once inspections have run.")
    else:
        subgroup_size = st.slider("Subgroup size (records per subgroup)", 3, 20, 5)
        df_sorted = df.sort_values("timestamp").reset_index(drop=True)
        df_sorted["subgroup"] = df_sorted.index // subgroup_size

        # ---- X-bar & R chart on detection confidence as the measured variable ----
        st.markdown("#### X-bar & R Chart (detection confidence per subgroup)")
        grouped = df_sorted.groupby("subgroup")["det_confidence"]
        xbar = grouped.mean()
        rvals = grouped.apply(lambda s: s.max() - s.min())

        xbar_mean = xbar.mean()
        rbar = rvals.mean()
        A2 = {2: 1.880, 3: 1.023, 4: 0.729, 5: 0.577, 6: 0.483, 7: 0.419,
              8: 0.373, 9: 0.337, 10: 0.308}.get(subgroup_size, 0.577)
        D3 = {2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0.076, 8: 0.136, 9: 0.184, 10: 0.223}.get(subgroup_size, 0)
        D4 = {2: 3.267, 3: 2.574, 4: 2.282, 5: 2.114, 6: 2.004, 7: 1.924,
              8: 1.864, 9: 1.816, 10: 1.777}.get(subgroup_size, 2.114)

        ucl_x, lcl_x = xbar_mean + A2 * rbar, xbar_mean - A2 * rbar
        ucl_r, lcl_r = D4 * rbar, D3 * rbar

        colA, colB = st.columns(2)
        with colA:
            figx = go.Figure()
            figx.add_trace(go.Scatter(y=xbar.values, mode="lines+markers", name="X-bar",
                                       line=dict(color="#00e5ff")))
            figx.add_hline(y=xbar_mean, line_dash="dot", line_color="#e6edf3", annotation_text="CL")
            figx.add_hline(y=ucl_x, line_color="#ff5c5c", annotation_text="UCL")
            figx.add_hline(y=lcl_x, line_color="#ff5c5c", annotation_text="LCL")
            figx.update_layout(template="plotly_dark", paper_bgcolor="#161b22",
                               plot_bgcolor="#161b22", title="X-bar Chart",
                               margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(figx, use_container_width=True)
        with colB:
            figr = go.Figure()
            figr.add_trace(go.Scatter(y=rvals.values, mode="lines+markers", name="Range",
                                       line=dict(color="#ffb703")))
            figr.add_hline(y=rbar, line_dash="dot", line_color="#e6edf3", annotation_text="CL")
            figr.add_hline(y=ucl_r, line_color="#ff5c5c", annotation_text="UCL")
            figr.add_hline(y=lcl_r, line_color="#ff5c5c", annotation_text="LCL")
            figr.update_layout(template="plotly_dark", paper_bgcolor="#161b22",
                               plot_bgcolor="#161b22", title="R Chart",
                               margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(figr, use_container_width=True)

        # ---- P chart: proportion defective per hour ----
        st.markdown("#### P Chart (proportion of inspected items flagged defective, per hour)")
        st.caption("Approximated using defect counts per hour vs. an assumed inspection "
                   "volume; wire this to your real per-hour throughput for exact figures.")
        df["hour"] = df["timestamp"].dt.floor("h")
        hourly_defects = df.groupby("hour").size()
        assumed_n = st.number_input("Assumed items inspected per hour (n)", min_value=1,
                                     value=100, step=10)
        p = (hourly_defects / assumed_n).clip(upper=1.0)
        pbar = p.mean()
        sigma_p = np.sqrt(pbar * (1 - pbar) / assumed_n)
        ucl_p, lcl_p = min(1.0, pbar + 3 * sigma_p), max(0.0, pbar - 3 * sigma_p)

        figp = go.Figure()
        figp.add_trace(go.Scatter(x=p.index, y=p.values, mode="lines+markers", name="p",
                                   line=dict(color="#8c6cff")))
        figp.add_hline(y=pbar, line_dash="dot", line_color="#e6edf3", annotation_text="CL")
        figp.add_hline(y=ucl_p, line_color="#ff5c5c", annotation_text="UCL")
        figp.add_hline(y=lcl_p, line_color="#ff5c5c", annotation_text="LCL")
        figp.update_layout(template="plotly_dark", paper_bgcolor="#161b22",
                           plot_bgcolor="#161b22", title="P Chart — Fraction Defective",
                           margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(figp, use_container_width=True)

# ============================================================================
# TAB 4 — DEFECT DATABASE
# ============================================================================
with tabs[3]:
    st.subheader("Defect Records & Image Archive")
    df = load_defects_df()

    if df.empty:
        st.info("No records in the database yet.")
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            type_filter = st.multiselect("Filter by defect type", DEFECT_CLASSES, default=DEFECT_CLASSES)
        with col2:
            shift_filter = st.multiselect("Filter by shift", sorted(df["shift"].unique().tolist()),
                                          default=sorted(df["shift"].unique().tolist()))
        with col3:
            search_id = st.text_input("Filter by Product/Batch ID contains", "")

        filtered = df[df["defect_type"].isin(type_filter) & df["shift"].isin(shift_filter)]
        if search_id:
            filtered = filtered[filtered["product_id"].str.contains(search_id, case=False, na=False)]

        st.dataframe(filtered.drop(columns=["image_path"]), use_container_width=True, height=320)

        st.download_button("⬇️ Export filtered records as CSV",
                           data=filtered.to_csv(index=False).encode("utf-8"),
                           file_name="defect_records.csv", mime="text/csv")

        st.divider()
        st.markdown("#### Image Archive Gallery (most recent 12)")
        gallery = filtered.head(12)
        cols = st.columns(4)
        for i, (_, row) in enumerate(gallery.iterrows()):
            with cols[i % 4]:
                if os.path.exists(row["image_path"]):
                    st.image(row["image_path"], caption=f"{row['defect_type']} · {row['timestamp']}",
                             use_container_width=True)

# ============================================================================
# TAB 5 — TRAIN MODEL (YOLOv11 training pipeline wrapper)
# ============================================================================
with tabs[4]:
    st.subheader("YOLOv11 Custom Defect Detector — Training Pipeline")
    st.markdown("""
Prepare your dataset in standard **YOLO format**:

```
defect_dataset/
├── images/
│   ├── train/*.jpg
│   └── val/*.jpg
├── labels/
│   ├── train/*.txt      # class x_center y_center width height (normalized)
│   └── val/*.txt
└── data.yaml
```

Example `data.yaml`:
```yaml
path: defect_dataset
train: images/train
val: images/val
names:
  0: scratch
  1: dent
  2: discoloration
  3: contamination
```
""")

    colA, colB, colC = st.columns(3)
    with colA:
        data_yaml = st.text_input("Path to data.yaml", value="defect_dataset/data.yaml")
        base_model = st.selectbox("Base model", ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt"])
    with colB:
        epochs = st.number_input("Epochs", min_value=1, value=100, step=10)
        imgsz = st.selectbox("Image size", [416, 512, 640, 768], index=2)
    with colC:
        batch = st.number_input("Batch size", min_value=1, value=16, step=1)
        project_name = st.text_input("Run name", value="defect_detector_v1")

    st.caption("Training runs the real `ultralytics` training API against your dataset. "
               "It requires the files above to exist locally and a GPU is strongly "
               "recommended for realistic epoch counts.")

    if st.button("🚀 Start training", type="primary"):
        if not ULTRALYTICS_OK:
            st.error("`ultralytics` is not installed. Run: pip install ultralytics")
        elif not os.path.exists(data_yaml):
            st.error(f"data.yaml not found at: {data_yaml}")
        else:
            try:
                with st.spinner("Training in progress — check your terminal for detailed logs..."):
                    train_model = YOLO(base_model)
                    train_model.train(data=data_yaml, epochs=int(epochs), imgsz=int(imgsz),
                                      batch=int(batch), name=project_name)
                st.success(f"Training complete. Weights saved under runs/detect/{project_name}/weights/best.pt")
                st.info("Paste that path into the sidebar 'YOLOv11 weights path' field to use it for inference.")
            except Exception as e:
                st.error(f"Training failed: {e}")

    st.divider()
    st.markdown("#### EfficientNet-B2 Classifier Fine-Tuning (reference snippet)")
    st.code("""
import torch, torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader

model = models.efficientnet_b2(weights="IMAGENET1K_V1")
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 4)  # 4 defect classes

train_tf = transforms.Compose([
    transforms.Resize((260, 260)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])
train_ds = datasets.ImageFolder("defect_crops/train", transform=train_tf)
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
criterion = nn.CrossEntropyLoss()

model.train()
for epoch in range(20):
    for x, y in train_dl:
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

torch.save(model.state_dict(), "effnet_b2_defects.pt")
""", language="python")

# ============================================================================
# TAB 6 — ABOUT
# ============================================================================
with tabs[5]:
    st.subheader("About this system")
    st.markdown("""
This app demonstrates an end-to-end **AI-powered visual quality control**
workflow for manufacturing lines:

1. **Input** — webcam snapshots, uploaded video, or single images.
2. **Detection** — Ultralytics YOLOv11 locates defect regions.
3. **Classification** — EfficientNet-B2 assigns a fine-grained defect type
   (scratch / dent / discoloration / contamination).
4. **Explanation** — Gemini Vision (or an offline rule-based fallback)
   proposes a probable root cause and corrective action.
5. **Storage** — every detection, its crop, and the analysis are archived
   in a local SQLite database + image folder.
6. **Analytics** — a live dashboard (defect rate, type mix, location
   heatmap) and SPC charts (X-bar/R, P) support process-control decisions.

**To go from demo to production:** collect and annotate a real defect
dataset in YOLO format, train YOLOv11 and fine-tune EfficientNet-B2 on it
(see the *Train Model* tab), and supply a Gemini API key in the sidebar for
live AI-generated root-cause narratives.
""")