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
    if "myocardial" in n or n.startswith("mi"):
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
def load_embedder():
    # Same embedder as Orange's "Image Embedding" widget (Inception v3)
    from orangecontrib.imageanalytics.image_embedder import ImageEmbedder
    return ImageEmbedder(model="inception-v3")


st.title("🫀 ECG Image Classification")
st.markdown("### تصنيف صور تخطيط القلب")
st.caption("Orange workflow: Image Embedding (Inception v3) → Logistic Regression · "
           "Mendeley ECG Images dataset of Cardiac Patients")

try:
    model = load_model()
except Exception as e:  # noqa: BLE001
    st.error(f"لم أستطع قراءة ملف النموذج ecg_model.pkcls ({type(e).__name__}: {e})")
    st.stop()

domain = getattr(model, "original_domain", model.domain)
classes = list(domain.class_var.values)

uploaded = st.file_uploader("Upload an ECG image - ارفع صورة تخطيط القلب",
                            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])

if uploaded is not None:
    st.image(uploaded, caption=uploaded.name, use_container_width=True)
    if st.button("Classify - صنّف الصورة", use_container_width=True):
        suffix = Path(uploaded.name).suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getvalue())
            path = tmp.name
        with st.spinner("جاري تحليل الصورة... (Image Embedding)"):
            try:
                vectors = load_embedder()([path])
            except Exception as e:  # noqa: BLE001
                vectors = [None]
                err = f"{type(e).__name__}: {e}"
            else:
                err = "no answer from the embedding server"
        os.unlink(path)

        if vectors[0] is None:
            st.error("تعذّر تحويل الصورة إلى أرقام. حاول مرة أخرى بعد قليل.\n\n" + err)
            st.stop()

        vec = list(map(float, vectors[0]))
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
                     hide_index=True, use_container_width=True)

st.divider()
st.caption("For educational use only — not a medical diagnosis. للتعليم فقط وليس تشخيصاً طبياً.")
