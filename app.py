# -*- coding: utf-8 -*-
"""
ECG Image Classification app (Orange: Image Embedding Inception v3 + Logistic Regression)
تطبيق تصنيف صور تخطيط القلب - نموذج من برنامج Orange
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # no screen on the server

import pickle
import tempfile
import warnings
from pathlib import Path

import pandas as pd
import streamlit as st
import Orange

warnings.filterwarnings("ignore")

MODEL_FILE = Path(__file__).parent / "ecg_model.pkcls"

st.set_page_config(page_title="ECG Image Classification", page_icon="🫀", layout="centered")

# Arabic name for each class (matched by keywords in the folder name used in Orange)
def arabic_name(name):
    n = name.lower()
    if "history" in n or "pmi" in n:
        return "تاريخ سابق لاحتشاء عضلة القلب"
    if "myocard" in n or "infarction" in n or "infraction" in n or n.startswith("mi"):
        return "احتشاء عضلة القلب (جلطة قلبية)"
    if "abnormal" in n:
        return "ضربات قلب غير طبيعية"
    if "normal" in n:
        return "طبيعي"
    return name


@st.cache_resource
def load_model():
    with open(MODEL_FILE, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_squeezenet():
    # SqueezeNet runs inside the app itself (no internet server needed).
    # Same model and steps as Orange's Image Embedding widget (SqueezeNet).
    from orangecontrib.imageanalytics.squeezenet_model import SqueezenetModel
    return SqueezenetModel()


def embed_squeezenet(path):
    from PIL import Image
    model = load_squeezenet()
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize((227, 227), Image.LANCZOS)
    return model.predict(model.preprocess(img))


def embed_inception(path):
    """Send the image to Orange's embedding server, exactly like the
    Image Embedding widget does (RGB, 299x299 LANCZOS, JPEG)."""
    import random
    import uuid
    from io import BytesIO

    import requests
    from PIL import Image

    img = Image.open(path).convert("RGB").resize((299, 299), Image.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="JPEG")
    data = buf.getvalue()
    session = random.randint(1, int(1e10))
    last = ""
    for retry in range(1, 4):
        url = (f"https://api.garaza.io/image/inception-v3?machine={uuid.getnode()}"
               f"&session={session}&retry={retry}")
        try:
            r = requests.post(url, data=data, timeout=120,
                              headers={"Content-Type": "image/jpeg"})
            if r.ok and r.content:
                emb = r.json().get("embedding")
                if emb:
                    return emb, ""
            last = f"HTTP {r.status_code}: {r.text[:300]}"
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
    return None, last


def embed(path, n_features):
    if n_features == 1000:  # model trained in Orange with SqueezeNet
        try:
            return embed_squeezenet(path), ""
        except Exception as e:  # noqa: BLE001
            return None, f"{type(e).__name__}: {e}"
    return embed_inception(path)


st.title("🫀 ECG Image Classification")
st.markdown("### تصنيف صور تخطيط القلب")


try:
    model = load_model()
except Exception as e:  # noqa: BLE001
    st.error(f"لم أستطع قراءة ملف النموذج ecg_model.pkcls ({type(e).__name__}: {e})")
    st.stop()

domain = getattr(model, "original_domain", model.domain)
classes = list(domain.class_var.values)
EMBEDDER = "SqueezeNet" if len(domain.attributes) == 1000 else "Inception v3"
st.caption(f"Orange workflow: Image Embedding ({EMBEDDER}) → Logistic Regression · "
           "Mendeley ECG Images dataset of Cardiac Patients")

uploaded = st.file_uploader("Upload an ECG image - ارفع صورة تخطيط القلب",
                            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])

if uploaded is not None:
    st.image(uploaded, caption=uploaded.name, width="stretch")
    if st.button("Classify - صنّف الصورة", width="stretch"):
        suffix = Path(uploaded.name).suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getvalue())
            path = tmp.name
        with st.spinner("جاري تحليل الصورة... (Image Embedding)"):
            vector, err = embed(path, len(domain.attributes))
        os.unlink(path)

        if vector is None:
            st.error("تعذّر تحويل الصورة إلى أرقام. حاول مرة أخرى بعد قليل.")
            st.code(err)  # technical reason (send a screenshot of it)
            st.stop()

        vec = list(map(float, vector))
        names = [v.name for v in domain.attributes]
        feats = dict(zip([f"n{i}" for i in range(len(vec))], vec))
        row = [feats.get(n, 0.0) for n in names]
        table = Orange.data.Table.from_list(domain, [row + [None]])
        pred, probs = model(table, model.ValueProbs)
        label = classes[int(pred[0])]
        p = probs[0]

        st.divider()
        msg = f"### النتيجة: {arabic_name(label)}\n**{label}** — الثقة: **{p[int(pred[0])]:.0%}**"
        if arabic_name(label) == "طبيعي":
            st.success(msg)
        else:
            st.error(msg)

        df = pd.DataFrame({
            "Class - الفئة": [f"{c} - {arabic_name(c)}" for c in classes],
            "Probability - الاحتمال": [float(x) for x in p],
        }).sort_values("Probability - الاحتمال", ascending=False)
        st.dataframe(df.style.format({"Probability - الاحتمال": "{:.1%}"}),
                     hide_index=True, width="stretch")

st.divider()
st.caption("For educational use only — not a medical diagnosis. للتعليم فقط وليس تشخيصاً طبياً.")
