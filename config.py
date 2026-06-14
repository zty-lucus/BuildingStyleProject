"""Global configuration for the Building Style Recognition System."""

import os

# === HuggingFace Mirror (for users in China) ===
# Set HF_ENDPOINT before importing any model libraries
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# === Path Configuration ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
IMAGE_DIR = os.path.join(BASE_DIR, "images")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# SAM model checkpoint path (update to your local path)
SAM_CHECKPOINT = os.environ.get(
    "SAM_CHECKPOINT",
    os.path.join(MODEL_DIR, "sam_vit_b_01ec64.pth"),
)

# Dataset root directory
DATASET_DIR = os.environ.get(
    "DATASET_DIR",
    r"D:\人工智能数据集\dataset",
)

# === Model Configuration ===
# ViT-L-14-336: 768-dim embeddings, 336px input, ~1.7GB VRAM
# ViT-B-32:     512-dim embeddings, 224px input, ~0.6GB VRAM
CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "openai"
DEVICE = "cpu"  # "cuda" or "cpu"
CPU_OFFLOAD = os.environ.get("CPU_OFFLOAD", "false").lower() == "true"

# === Segmentation Configuration ===
# "sam" for automatic SAM segmentation, "grounding_dino" for text-prompted
SEGMENTATION_BACKEND = os.environ.get("SEGMENTATION_BACKEND", "sam")
GROUNDING_DINO_MODEL = os.environ.get(
    "GROUNDING_DINO_MODEL", "IDEA-Research/grounding-dino-base"
)

# === Building Style Labels ===
STYLE_LABELS = [
    "Gothic architecture",
    "Baroque architecture",
    "Modern architecture",
    "Romanesque architecture",
    "Renaissance architecture",
    "Neoclassical architecture",
    "Art Nouveau architecture",
    "Brutalist architecture",
]

STYLE_LABELS_CN = {
    "Gothic architecture": "哥特式建筑",
    "Baroque architecture": "巴洛克建筑",
    "Modern architecture": "现代建筑",
    "Romanesque architecture": "罗马式建筑",
    "Renaissance architecture": "文艺复兴建筑",
    "Neoclassical architecture": "新古典主义建筑",
    "Art Nouveau architecture": "新艺术运动建筑",
    "Brutalist architecture": "粗野主义建筑",
}

# === Quality Thresholds ===
BLUR_THRESHOLD_CLEAN = 40   # For dataset cleaning (Laplacian variance)
BLUR_THRESHOLD_SAM = 120    # For SAM pipeline (stricter)
EDGE_MIN_PIXELS = 200       # Minimum edge pixels for quality check
SAM_MASK_MIN_AREA = 0.03    # Minimum mask area ratio (3% of image)

# === Quantum Analysis ===
QUANTUM_REGULARIZATION = 1e-10  # Small constant to avoid log(0)

# Ensure directories exist
for _dir in [DATA_DIR, OUTPUT_DIR, MODEL_DIR]:
    os.makedirs(_dir, exist_ok=True)
