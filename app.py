import io
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
import filters as f

st.set_page_config(page_title="Image Processing App", layout="wide")
st.title("Image Processing Web Application")

GOALS = ["Convert to grayscale", "Black & white", "Brighter / darker", "Improve contrast",
         "Fix dark / bright image", "Remove noise", "Blur / smooth", "Detect edges",
         "Sharpen", "Frequency filters", "Separate objects"]

def settings(goal):
    """Show the controls for one goal and return a function that applies it."""
    k = goal  # unique widget keys
    if goal == "Convert to grayscale":
        return f.to_gray
    if goal == "Black & white":
        t = st.slider("Threshold", 0, 255, 128, key=k)
        return lambda x: f.threshold(x, t)
    if goal == "Brighter / darker":
        b = st.slider("Brightness", -150, 150, 40, key=k)
        return lambda x: f.brightness(x, b)
    if goal == "Improve contrast":
        m = st.radio("Method", ["Stretch", "Equalize (gray result)"], key=k)
        return f.contrast_stretch if m == "Stretch" else f.histogram_equalization
    if goal == "Fix dark / bright image":
        g = st.slider("Gamma (below 1 brightens)", 0.1, 3.0, 0.6, key=k)
        return lambda x: f.gamma_correction(x, g)
    if goal == "Remove noise":
        m = st.radio("Noise type", ["Salt & pepper dots", "General grain"], key=k)
        n = st.slider("Filter size", 3, 9, 3, 2, key=k + "n")
        func = f.median_filter if m.startswith("Salt") else f.average_filter
        return lambda x: f.per_channel(x, func, n)
    if goal == "Blur / smooth":
        m = st.radio("Type", ["Average", "Gaussian", "Butterworth"], key=k)
        if m == "Average":
            n = st.slider("Filter size", 3, 15, 5, 2, key=k + "n")
            return lambda x: f.per_channel(x, f.average_filter, n)
        d = st.slider("Cutoff (smaller = more blur)", 5, 150, 40, key=k + "d")
        return lambda x: f.low_pass(x, d, m.lower())
    if goal == "Detect edges":
        m = st.radio("Method", ["Sobel", "Laplacian"], key=k)
        return f.sobel if m == "Sobel" else f.laplacian
    if goal == "Sharpen":
        d = st.slider("Cutoff", 5, 150, 40, key=k)
        a = st.slider("Strength", 0.1, 3.0, 1.0, key=k + "a")
        return lambda x: f.butterworth_sharpen(x, d, a)
    if goal == "Frequency filters":
        kind = st.radio("Shape", ["Ideal", "Gaussian"], key=k)
        mode = st.radio("Pass", ["Low pass", "High pass"], key=k + "m")
        d = st.slider("Cutoff", 5, 150, 30, key=k + "d")
        func = f.low_pass if mode == "Low pass" else f.high_pass
        return lambda x: func(x, d, kind.lower())
    m = st.radio("Method", ["Edges + hole filling", "KNN color"], key=k)
    if m == "KNN color":
        n = st.slider("K", 1, 15, 5, 2, key=k + "k")
        st.caption("Works best when the object is in the middle of the image.")
        return lambda x: f.knn_segmentation(x, n)
    t = st.slider("Edge threshold", 10, 255, 80, key=k + "t")
    return lambda x: f.edge_segmentation(x, t)

upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if upload is None:
    st.info("Upload a JPG or PNG image to start.")
    st.stop()

picture = ImageOps.exif_transpose(Image.open(upload))
picture = picture.convert("L" if picture.mode in ("L", "LA") else "RGB")
picture.thumbnail((1000, 1000))  # keeps processing fast
image = np.array(picture)

with st.sidebar:
    if st.checkbox("Add salt & pepper noise (for testing)"):
        image = f.add_salt_pepper(image, st.slider("Noise amount", 0.01, 0.30, 0.05))
    chosen = st.multiselect("What do you need? (applied in order)", GOALS)
    steps = []
    for goal in chosen:
        st.subheader(goal)
        steps.append(settings(goal))
    apply = st.button("Apply", type="primary", disabled=not chosen)

if apply:
    result = image
    with st.spinner("Processing..."):
        for step in steps:
            result = step(result)
    st.session_state.result = (upload.file_id, result)

left, right = st.columns(2)
left.subheader("Original")
left.image(image)
right.subheader("Result")
saved = st.session_state.get("result")
if saved and saved[0] == upload.file_id:
    right.image(saved[1])
    buffer = io.BytesIO()
    Image.fromarray(saved[1]).save(buffer, format="PNG")
    right.download_button("Download result", buffer.getvalue(), "result.png", "image/png")
else:
    right.info("Choose what you need from the sidebar, then click Apply.")
