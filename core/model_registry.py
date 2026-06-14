"""Central model configuration registry.

Provides a single source of truth for model-specific parameters
(embedding dimension, image size, patch size) so that no module
needs to hardcode these values.
"""

MODEL_REGISTRY: dict[str, dict] = {
    "ViT-B-32": {
        "embedding_dim": 512,
        "image_size": 224,
        "patch_size": 32,
        "pretrained_options": ["openai", "laion2b_s34b_b79k"],
    },
    "ViT-B-16": {
        "embedding_dim": 512,
        "image_size": 224,
        "patch_size": 16,
        "pretrained_options": ["openai", "laion2b_s34b_b79k"],
    },
    "ViT-L-14": {
        "embedding_dim": 768,
        "image_size": 224,
        "patch_size": 14,
        "pretrained_options": ["openai", "laion2b_s32b_b82k"],
    },
    "ViT-L-14-336": {
        "embedding_dim": 768,
        "image_size": 336,
        "patch_size": 14,
        "pretrained_options": ["openai"],
    },
    "ViT-H-14": {
        "embedding_dim": 1024,
        "image_size": 224,
        "patch_size": 14,
        "pretrained_options": ["laion2b_s32b_b79k"],
    },
    "ViT-bigG-14": {
        "embedding_dim": 1280,
        "image_size": 224,
        "patch_size": 14,
        "pretrained_options": ["laion2b_s39b_b160k"],
    },
    "ViT-SO400M-14-SigLIP-384": {
        "embedding_dim": 1152,
        "image_size": 384,
        "patch_size": 14,
        "pretrained_options": ["webli"],
    },
    "ViT-B-16-SigLIP-256": {
        "embedding_dim": 768,
        "image_size": 256,
        "patch_size": 16,
        "pretrained_options": ["webli"],
    },
}


def get_model_config(model_name: str) -> dict:
    """Get the configuration dictionary for a model.

    Args:
        model_name: OpenCLIP model name (e.g. "ViT-L-14-336").

    Returns:
        Configuration dict with keys: embedding_dim, image_size, patch_size.

    Raises:
        ValueError: If the model name is not in the registry.
    """
    if model_name not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {available}"
        )
    return MODEL_REGISTRY[model_name]


def get_embedding_dim(model_name: str) -> int:
    """Get the embedding dimension for a model."""
    return get_model_config(model_name)["embedding_dim"]


def get_image_size(model_name: str) -> int:
    """Get the native input image size for a model."""
    return get_model_config(model_name)["image_size"]


def get_patch_size(model_name: str) -> int:
    """Get the patch size for a ViT model."""
    return get_model_config(model_name)["patch_size"]


def get_patch_grid(
    model_name: str, image_size: int | None = None
) -> tuple[int, int]:
    """Compute the patch grid dimensions for a given model and image size.

    Args:
        model_name: OpenCLIP model name.
        image_size: Input image size. Uses the model's native size if None.

    Returns:
        Tuple of (grid_height, grid_width).
    """
    config = get_model_config(model_name)
    size = image_size or config["image_size"]
    patch = config["patch_size"]
    grid_h = size // patch
    grid_w = size // patch
    return (grid_h, grid_w)
