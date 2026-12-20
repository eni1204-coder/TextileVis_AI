import os
from functools import lru_cache
from huggingface_hub import hf_hub_download
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

REPO_ID = "Emi134340/textilevis"
FILENAME = "resnet50_fabric_defects (2).pth"

# Class mapping aligned with your dataset and recommendation keys
CLASS_NAMES = [
    "needle mark",
    "hole",
    "missing yarn",
    "stain",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Standard ResNet-50 preprocessing
WEIGHTS = ResNet50_Weights.DEFAULT
INFER_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=WEIGHTS.transforms().mean,
        std=WEIGHTS.transforms().std,
    ),
])


@lru_cache(maxsize=1)
def load_model():
    """Download the model from Hugging Face (cached locally) and load it."""
    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
    )

    model = resnet50(weights=None)
    # Wrapped in nn.Sequential to match fc.1.weight and fc.1.bias in state_dict
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(model.fc.in_features, len(CLASS_NAMES)),
    )

    state_dict = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def predict_defect(image: Image.Image) -> tuple[str, float]:
    """Predict fabric defect class and confidence score."""
    model = load_model()
    tensor = INFER_TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        confidence, pred_idx = torch.max(probs, dim=1)

    return CLASS_NAMES[pred_idx.item()], float(confidence.item())
