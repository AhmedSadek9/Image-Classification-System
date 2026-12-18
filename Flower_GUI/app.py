"""Flora AI — local flower recognition interface."""
from pathlib import Path
from io import BytesIO
import csv
import hashlib
import html
import pandas as pd
import streamlit as st
from model_loader import (
    MODEL_NAMES, MODEL_PATHS, WEIGHTS, ENSEMBLE, COMPARE,
    locate_root, load_labels, checkpoint_stamp, load_model, requested_models,
)
from inference import decode_image, predict_image
from results import reported_table, benchmark_table

st.set_page_config(page_title="Flora AI | Petals to the Metal", page_icon="🌿", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2.4rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {border-right: 1px solid #D6E1D4;}
.flora-kicker {font-size: 0.8rem; letter-spacing: .12em; font-weight: 700; color: #42644E; text-transform: uppercase;}
.flora-heading {font-size: clamp(2rem, 4vw, 3.4rem); line-height: 1.13; color: #19392B; font-weight: 750; margin: .35rem 0 .5rem;}
.flora-lead {color: #4E6356; margin: 0 0 1.8rem; max-width: 660px; font-size: 1rem;}
.flora-hero {background: #E3EDDF; border: 1px solid #D2E2CD; border-radius: 16px; padding: 1.5rem; margin-bottom: 1.4rem;}
.flora-answer {background: #E3EDDF; border: 1px solid #CEE2C9; border-radius: 16px; padding: 1.2rem 1.4rem; margin-bottom: 1.15rem;}
.flora-answer h2 {font-size: 2rem; margin: .35rem 0; text-transform: capitalize;}
.flora-answer p {margin: .3rem 0; color: #365743;}
[data-testid="stMetric"] {border: 1px solid #D7E4D4; padding: .85rem 1rem; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def cached_model(root, name, device, stamp):
    return load_model(root, name, device)

@st.cache_data(show_spinner=False)
def demo_samples(root):
    pipe = Path(root) / "Shared_Data_Pipeline"
    # One deterministic example per class, drawn from the already-evaluated test manifest.
    with (pipe / "shared/test.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    picked = {}
    raw = (pipe / "data/raw").resolve()
    for row in rows:
        cid = int(row["class_id"])
        if cid not in picked:
            path = (raw / row["relative_path"]).resolve()
            if path.is_relative_to(raw) and path.is_file():
                picked[cid] = (str(path), row["class_name"], row["image_id"])
    return picked

def get_runtime():
    import torch
    import torchvision
    return torch, torchvision

def hero(kicker, title, lead):
    st.markdown(f'<div class="flora-kicker">{html.escape(kicker)}</div>'
                f'<div class="flora-heading">{html.escape(title)}</div>'
                f'<p class="flora-lead">{html.escape(lead)}</p>', unsafe_allow_html=True)

def result_table(result):
    rows = []
    for name, preds in result["ranked"].items():
        best = preds[0]
        rows.append({"Model": name, "Top prediction": best["flower"].title(),
                     "Softmax score (%)": best["probability"] * 100,
                     "Forward + output (ms)": result["forward_ms"].get(name)})
    return pd.DataFrame(rows)

def display_result(result, true_label=None):
    primary = result["primary"]
    best = result["ranked"][primary][0]
    st.markdown(f'<div class="flora-answer"><div class="flora-kicker">{html.escape(primary)} prediction</div>'
                f'<h2>{html.escape(best["flower"])}</h2>'
                f'<p>{best["probability"]:.1%} model score · Class {best["class_id"]}</p></div>',
                unsafe_allow_html=True)
    cols = st.columns(2)
    cols[0].metric("Live processing time", f'{result["elapsed_ms"]:.1f} ms')
    cols[1].metric("Device", "GPU" if result["device"].startswith("cuda") else "CPU")
    if true_label is not None:
        if best["flower"] == true_label:
            st.success(f"Matches known sample label: {true_label.title()}")
        else:
            st.warning(f"Known sample label: {true_label.title()} · prediction differs")
    st.subheader("Top 5 predictions")
    for rank, item in enumerate(result["ranked"][primary], 1):
        left, right = st.columns([4, 1])
        left.write(f'{rank}. {item["flower"].title()}')
        right.write(f'{item["probability"]:.1%}')
        st.progress(float(np_clip(item["probability"])))
    st.caption("Scores are model probabilities, not calibrated certainty. The classifier always chooses among 104 known flower types.")
    if len(result["ranked"]) > 1:
        st.subheader("CNN comparison")
        st.dataframe(result_table(result), hide_index=True, use_container_width=True,
                    column_config={"Softmax score (%)": st.column_config.NumberColumn(format="%.2f"),
                                   "Forward + output (ms)": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Each CNN score uses its own softmax. The ensemble combines the four probability vectors using fixed validation-selected weights.")

def np_clip(v):
    return max(0.0, min(1.0, v))

def report_failure(exc):
    st.error(f"Unable to complete the prediction: {exc}")
    st.caption("Check the checkpoint location, class mapping and compatible PyTorch/torchvision installation. No project files were modified.")

with st.sidebar:
    st.markdown("## 🌿 Flora AI")
    st.caption("Petals to the Metal")
    page = st.radio("Navigate", ["Image explorer", "Batch prediction", "Model results", "System check"], label_visibility="collapsed")
    st.divider()
    try:
        guessed = str(locate_root())
    except FileNotFoundError:
        guessed = str(Path(__file__).resolve().parent.parent)
    root_text = st.text_input("Project folder", value=guessed, help="The Final Project directory containing Shared_Data_Pipeline and the model folders.")
    try:
        root = Path(root_text).expanduser().resolve()
        labels = load_labels(root)
        st.caption("104 classes · mapping verified")
        root_error = None
    except Exception as exc:
        root_error = exc
        root = None
        labels = None
        st.warning("Project mapping unavailable.")
    try:
        torch, torchvision = get_runtime()
        gpu = torch.cuda.is_available()
        chosen_device = st.radio("Inference device", ["CUDA GPU", "CPU"] if gpu else ["CPU"])
        device = "cuda" if chosen_device == "CUDA GPU" else "cpu"
        st.caption(torch.cuda.get_device_name(0) if device == "cuda" else "Local CPU")
        runtime_error = None
    except Exception as exc:
        runtime_error = exc
        st.warning("PyTorch runtime unavailable.")
        device = "cpu"
    st.divider()
    st.caption("Alexandria National University · Deep Learning Final Project")

if page in ("Image explorer", "Batch prediction", "System check"):
    if root_error:
        st.error(f"Project setup: {root_error}")
    if runtime_error:
        st.error(f"Runtime setup: {runtime_error}")

def get_model(name):
    return cached_model(str(root), name, device, checkpoint_stamp(root, name))

def can_predict():
    return root_error is None and runtime_error is None

options = [ENSEMBLE, COMPARE, *MODEL_NAMES]
if page == "Image explorer":
    hero("Flower identification", "Discover the flower.", "Upload a photograph or explore a known dataset example. Compare the trained CNNs in real time.")
    left, right = st.columns([1, 1], gap="large")
    with left:
        mode = st.selectbox("Prediction model", options, help="Weighted Ensemble uses the original four CNNs; Compare all CNNs displays their individual predictions and ensemble result.")
        source = st.radio("Image source", ["Upload image", "Dataset example"], horizontal=True)
        data, true_label = None, None
        if source == "Upload image":
            f = st.file_uploader("Choose a JPG, PNG or WebP", type=["jpg", "jpeg", "png", "webp"], key="single_upload")
            if f:
                data = f.getvalue()
        elif root is not None:
            try:
                samples = demo_samples(str(root))
                if samples:
                    cid = st.selectbox("Select a flower", sorted(samples), format_func=lambda i: samples[i][1].title())
                    path, true_label, _ = samples[cid]
                    data = Path(path).read_bytes()
                    st.caption("Known test example for demonstration only; no training or tuning.")
                else:
                    st.info("No local dataset examples found. Upload a photo instead.")
            except Exception as exc:
                st.warning(f"Dataset examples unavailable: {exc}")
        image = None
        if data:
            try:
                image = decode_image(data)
                preview = image.copy()
                preview.thumbnail((850, 510))
                st.image(preview, use_container_width=True)
                st.caption(f"{image.width} × {image.height} px")
            except Exception as exc:
                st.error(f"Cannot open image: {exc}")
        if mode in (ENSEMBLE, COMPARE):
            st.caption("Validation-selected voting: CustomCNN 35% · VGG16 25% · ResNet50 30% · GoogLeNet 10%")
        stamp = (str(root), device, mode, hashlib.sha256(data).hexdigest()) if data else None
        pressed = st.button("Identify flower", type="primary", use_container_width=True, disabled=not (image is not None and can_predict()))
        if pressed:
            st.session_state.pop("single_result", None)
            try:
                with st.spinner("Loading selected weights and classifying your image…"):
                    result = predict_image(root, image, mode, device, labels, get_model)
                st.session_state.single_result = (stamp, result)
            except Exception as exc:
                report_failure(exc)
    with right:
        saved = st.session_state.get("single_result")
        if stamp is not None and saved and saved[0] == stamp:
            display_result(saved[1], true_label)
        else:
            st.markdown('<div class="flora-hero"><h3>Prediction results</h3><p>Your predicted flower, top five classes and measured inference time will appear here after you run the model.</p></div>',
                        unsafe_allow_html=True)
            st.caption("For best results, use a clear photo of a single flower. Non-flower images can still receive a class prediction.")

elif page == "Batch prediction":
    hero("Multiple images", "Classify a collection.", "Run one selected model or the weighted ensemble on up to 30 images, then export the results.")
    mode = st.selectbox("Prediction model", [ENSEMBLE, *MODEL_NAMES], key="batch_mode")
    files = st.file_uploader("Upload images", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True, key="batch_upload")
    stamp = (str(root), device, mode, tuple((f.name, hashlib.sha256(f.getvalue()).hexdigest()) for f in files))
    if len(files) > 30:
        st.warning("Please select 30 images or fewer.")
    if st.button("Run batch classification", type="primary", disabled=not (0 < len(files) <= 30 and can_predict())):
        st.session_state.pop("batch_result", None)
        rows = []
        progress = st.progress(0)
        try:
            with st.spinner("Loading selected checkpoints…"):
                loaded = {n: get_model(n) for n in requested_models(mode)}
            for i, f in enumerate(files):
                try:
                    result = predict_image(root, decode_image(f.getvalue()), mode, device, labels, lambda n: loaded[n])
                    best = result["ranked"][result["primary"]][0]
                    rows.append({"filename": f.name, "model": mode, "prediction": best["flower"],
                                 "class_id": best["class_id"], "score": best["probability"],
                                 "processing_ms": round(result["elapsed_ms"], 3), "status": "OK"})
                except Exception as exc:
                    rows.append({"filename": f.name, "model": mode, "status": f"ERROR: {exc}"})
                progress.progress((i + 1) / len(files))
            st.session_state.batch_result = (stamp, rows)
        except Exception as exc:
            report_failure(exc)
    saved = st.session_state.get("batch_result")
    if saved and saved[0] == stamp:
        df = pd.DataFrame(saved[1])
        st.metric("Successfully classified", f'{sum(df.status == "OK")} / {len(df)}')
        st.dataframe(df, hide_index=True, use_container_width=True)
        # Prevent spreadsheet formula execution from untrusted filenames when exporting.
        export = df.copy()
        for col in export.select_dtypes(include=["object"]).columns:
            export[col] = export[col].map(lambda v: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v)
        st.download_button("Download prediction CSV", export.to_csv(index=False).encode("utf-8-sig"),
                           "flora_batch_predictions.csv", "text/csv")

elif page == "Model results":
    hero("Held-out test evaluation", "How the models compare.", "Original recorded results for 3,712 test images. These figures are separate from live single-image predictions.")
    a, b, c = st.columns(3)
    a.metric("Best recorded accuracy", "93.08%", "Weighted Ensemble", delta_color="off")
    b.metric("Best individual accuracy", "92.94%", "ResNet50", delta_color="off")
    c.metric("Flower classes", "104")
    df = reported_table()
    st.subheader("Accuracy and macro F1")
    st.bar_chart(df.set_index("Model"), color=["#276749", "#A3B893"])
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.caption("Qwen-VL uses a frozen class-constrained zero-shot prompt and is included here for evaluation comparison only; live Qwen inference runs in a separate environment and is not part of the CNN ensemble.")
    st.subheader("Standardized CNN inference benchmark")
    bench = benchmark_table()
    st.bar_chart(bench.set_index("Model")[["Compute ms/image", "Wall ms/image"]], color=["#276749", "#A3B893"])
    st.dataframe(bench, hide_index=True, use_container_width=True)
    st.caption("RTX 4050 Laptop GPU · FP32 · batch size 16 · 3,712 test images. Compute excludes data loading and host transfers; wall time includes them. Neither includes warm-up or checkpoint loading. The CustomCNN benchmark differs from the original evaluation by one correct prediction; both are preserved.")
    with st.expander("Dataset and ensemble protocol"):
        st.write("Training: 10,191 · validation: 2,548 · test: 3,712 · 104 classes.")
        st.table(pd.DataFrame({"CNN": list(WEIGHTS), "Voting weight": [f"{w:.0%}" for w in WEIGHTS.values()]}))
        st.write("Weights were selected on validation data, not the test split. Qwen-VL is not included in the ensemble.")

else:
    hero("Local deployment", "System check.", "Verify the original model files and inference environment without creating new checkpoints.")
    if root is not None:
        rows = []
        for name, rel in MODEL_PATHS.items():
            try:
                size, _ = checkpoint_stamp(root, name)
                status = "Present"
                size = f"{size / 1024**2:.1f} MiB"
            except Exception as exc:
                status, size = str(exc), "—"
            rows.append({"Model": name, "Checkpoint": rel, "Size": size, "File check": status})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("Present means file exists and is larger than 1 MiB; strict deserialization is verified on load.")
    if runtime_error is None:
        st.write(f"PyTorch: {torch.__version__} · torchvision: {torchvision.__version__} · CUDA available: {torch.cuda.is_available()}")
    if st.button("Check strict model loading", type="primary", disabled=not can_predict()):
        for n in MODEL_NAMES:
            try:
                with st.spinner(f"Checking {n}…"):
                    get_model(n)
                st.success(f"{n}: checkpoint loaded strictly.")
            except Exception as exc:
                st.error(f"{n}: {exc}")
    st.caption("The app never trains models, writes to the shared data folder, downloads CNN weights, or changes evaluation results.")
