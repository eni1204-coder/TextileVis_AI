from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

from recommendations import get_recommendation

# Class mapping aligned with the dataset and recommendation keys
CLASS_NAMES = [
    "needle mark",
    "hole",
    "missing yarn",
    "stain",
]

MODEL_PATH = Path("model.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Standard ResNet-50 normalization from torchvision weights
WEIGHTS = ResNet50_Weights.DEFAULT
INFER_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=WEIGHTS.transforms().mean,
        std=WEIGHTS.transforms().std,
    ),
])


@st.cache_resource
def load_model():
    """Load fine-tuned ResNet-50 weights if model.pth exists."""
    if not MODEL_PATH.exists():
        return None

    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def predict_defect(image: Image.Image) -> tuple[str, float]:
    """
    Predict fabric defect class and confidence score using ResNet-50.
    Falls back to a placeholder prediction if model.pth is not found.
    """
    model = load_model()
    if model is None:
        return "hole", 0.95

    tensor = INFER_TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        confidence, pred_idx = torch.max(probs, dim=1)

    return CLASS_NAMES[pred_idx.item()], float(confidence.item())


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
    st.set_page_config(page_title="TexiInspect AI", layout="centered")
    st.title("TexiInspect AI")
    st.write("Upload a fabric image to detect defects, dominant color, and recommended actions.")

    if not MODEL_PATH.exists():
        st.info(
            "No trained `model.pth` found in the app directory. "
            "Running with the placeholder defect prediction (`hole`, 95%)."
        )

    uploaded_file = st.file_uploader(
        "Choose a fabric image",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Fabric Image", use_container_width=True)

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
