from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F

from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn
from torchvision import transforms


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
REFERENCE_FILE = PROJECT_DIR / "reference_data.npz"


# --------------------------------------------------
# Load model and reference data
# --------------------------------------------------

@st.cache_resource
def load_swav_model():
    """Load the pretrained SwAV encoder once."""
    model = torch.hub.load(
        "facebookresearch/swav:main",
        "resnet50",
        pretrained=True,
        trust_repo=True
    )

    # Return the 2048-dimensional features
    model.fc = nn.Identity()
    model.eval()

    return model


@st.cache_data
def load_reference_data():
    """Load precomputed fingerprints, paths, and labels."""
    with np.load(REFERENCE_FILE, allow_pickle=False) as data:
        fingerprints = data["fingerprints"].copy()
        paths = data["paths"].copy()
        labels = data["labels"].copy()

    return fingerprints, paths, labels


# Same preprocessing as in the notebook
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# Fingerprint generation
# --------------------------------------------------

def split_into_patches(image):
    """Split an image into four equally sized patches."""
    width, height = image.size

    mid_x = width // 2
    mid_y = height // 2

    return [
        image.crop((0, 0, mid_x, mid_y)),
        image.crop((mid_x, 0, width, mid_y)),
        image.crop((0, mid_y, mid_x, height)),
        image.crop((mid_x, mid_y, width, height))
    ]


def create_fingerprint(image, model):
    """Create one normalized mean fingerprint from four patches."""
    patches = split_into_patches(image)

    batch = torch.stack([
        preprocess(patch)
        for patch in patches
    ])

    with torch.inference_mode():
        patch_vectors = model(batch)

    mean_vector = patch_vectors.mean(dim=0)
    mean_vector = F.normalize(mean_vector, p=2, dim=0)

    return mean_vector.cpu().numpy()


# --------------------------------------------------
# App interface
# --------------------------------------------------

st.set_page_config(
    page_title="Material Similarity Search",
    layout="wide"
)

st.title("Material Similarity Search")

st.write(
    "Upload a material image to find visually similar "
    "reference images using SwAV fingerprints."
)

st.caption(
    "The similarity score is a cosine similarity, "
    "not a probability."
)

if not REFERENCE_FILE.exists():
    st.error(
        "reference_data.npz was not found. "
        "Create it in the notebook first."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Choose a material image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    try:
        with Image.open(uploaded_file) as uploaded_image:
            image = ImageOps.exif_transpose(uploaded_image).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("The selected file could not be opened as an image.")
        st.stop()

    # Resize uploaded images to the same size used in the dataset.
    # Images that are not square will be stretched.
    image = image.resize((200, 200), Image.Resampling.BILINEAR)

    st.subheader("Query image")
    st.image(image, width=250)

    with st.spinner("Generating fingerprint and searching..."):
        model = load_swav_model()
        reference_vectors, reference_paths, reference_labels = (
            load_reference_data()
        )

        query_vector = create_fingerprint(image, model)

        # Both query and reference fingerprints are normalized
        similarities = reference_vectors @ query_vector

        top_indices = np.argsort(-similarities)[:5]

    st.subheader("Top 5 reference images")

    columns = st.columns(5)

    for rank, (column, index) in enumerate(
        zip(columns, top_indices),
        start=1
    ):
        reference_path = Path(reference_paths[index])

        if not reference_path.is_absolute():
            reference_path = PROJECT_DIR / reference_path

        with column:
            st.markdown(f"**Rank {rank}**")

            if reference_path.exists():
                st.image(str(reference_path))
            else:
                st.warning("Reference image not found.")

            st.write(f"Material: **{reference_labels[index]}**")
            st.write(f"Similarity: **{similarities[index]:.3f}**")

    st.caption(
        "The reference database contains the front-lit KTH-TIPS "
        "images used in the original experiment."
    )