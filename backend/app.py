import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
import streamlit as st

from model import predict_defect
from recommendations import get_recommendation


def predict_color(image: Image.Image) -> str:
    """
    Extract the dominant fabric color as a hex string using K-Means clustering.
    """
    resized = image.convert("RGB").resize((100, 100))
    pixels = np.array(resized).reshape(-1, 3)

    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
    labels = kmeans.fit_predict(pixels)
    counts = np.bincount(labels)
    dominant_rgb = kmeans.cluster_centers_[np.argmax(counts)].astype(int)

    return f"#{dominant_rgb[0]:02x}{dominant_rgb[1]:02x}{dominant_rgb[2]:02x}"


def analyze_fabric(image: Image.Image) -> tuple[str, float, str, dict]:
    """Run defect prediction, color extraction, and recommendation lookup."""
    defect, confidence = predict_defect(image)
    color = predict_color(image)
    recommendation = get_recommendation(defect)
    return defect, confidence, color, recommendation


def main() -> None:
    st.set_page_config(page_title="TextileVis AI", layout="centered")
    st.title("TextileVis AI")
    st.write("Upload a fabric image to get the detection of the defects, dominant color, and recommended actions.")

    uploaded_file = st.file_uploader(
        "Choose a fabric image",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Fabric Image", width="stretch")

        if st.button("Analyze Fabric", type="primary"):
            with st.spinner("Analyzing fabric..."):
                defect, confidence, color_hex, rec = analyze_fabric(image)

            st.divider()
            col1, col2, col3 = st.columns(3)
            col1.metric("Defect", defect.title())
            col2.metric("Confidence", f"{confidence * 100:.1f}%")
            col3.metric("Severity", rec["severity"])

            st.markdown(
                f"**Dominant Color:** `{color_hex}` "
                f"<span style='display:inline-block;width:16px;height:16px;"
                f"background:{color_hex};border:1px solid #888;vertical-align:middle;"
                f"margin-left:6px;'></span>",
                unsafe_allow_html=True,
            )

            st.subheader(rec["title"])
            st.write(rec["description"])

            st.markdown("**Inspection Checklist**")
            for item in rec["inspection"]:
                st.markdown(f"- {item}")

            st.markdown("**Recommended Actions**")
            for item in rec["recommendations"]:
                st.markdown(f"- {item}")


if __name__ == "__main__":
    main()


