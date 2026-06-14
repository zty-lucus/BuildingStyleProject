"""CLIP feature extraction module.

Uses OpenCLIP to extract visual feature embeddings from building images.
These embeddings serve as input for style classification and quantum
information analysis.

Supports CPU offload for low-VRAM systems: when enabled, the model
stays on CPU and is moved to GPU only during inference.
"""

import logging
from typing import Optional

import numpy as np
import torch
from PIL import Image

import open_clip

from config import CLIP_MODEL_NAME, CLIP_PRETRAINED, DEVICE, CPU_OFFLOAD

logger = logging.getLogger(__name__)


class CLIPFeatureExtractor:
    """Extract image feature embeddings using a CLIP model.

    Attributes:
        model: The loaded CLIP model.
        preprocess: Image preprocessing transform for CLIP.
        device: Torch device (cuda or cpu).
        model_name: Name of the loaded CLIP model.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        pretrained: Optional[str] = None,
        device: Optional[str] = None,
        cpu_offload: Optional[bool] = None,
    ) -> None:
        """Initialize the CLIP feature extractor.

        Args:
            model_name: CLIP model architecture name. Defaults to config.
            pretrained: Pretrained weight source. Defaults to config.
            device: Torch device string. Defaults to config.
            cpu_offload: Keep model on CPU, move to GPU only during
                inference. Defaults to config.
        """
        self.model_name = model_name or CLIP_MODEL_NAME
        self.pretrained_source = pretrained or CLIP_PRETRAINED
        self.device = device or DEVICE
        self._offload = cpu_offload if cpu_offload is not None else CPU_OFFLOAD

        logger.info(
            "Loading CLIP model: %s (%s) on %s (offload=%s)",
            self.model_name,
            self.pretrained_source,
            self.device,
            self._offload,
        )

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained_source
        )

        if self._offload:
            self.model = self.model.cpu()
        else:
            self.model = self.model.to(self.device)

        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(self.model_name)

        logger.info("CLIP model loaded successfully")

    def _to_device(self) -> None:
        """Move model to GPU (used in CPU offload mode)."""
        if self._offload:
            self.model.to(self.device)

    def _to_cpu(self) -> None:
        """Move model back to CPU and clear GPU cache."""
        if self._offload:
            self.model.cpu()
            torch.cuda.empty_cache()

    @property
    def image_size(self) -> int:
        """Get the native input image size for the loaded model."""
        from core.model_registry import get_image_size
        return get_image_size(self.model_name)

    def extract_image_embedding(self, image: Image.Image) -> np.ndarray:
        """Extract a normalized feature embedding from a single image.

        Args:
            image: PIL Image in RGB mode.

        Returns:
            1-D NumPy array of shape (embedding_dim,) with L2-normalized
            CLIP features.
        """
        image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)

        self._to_device()
        try:
            with torch.no_grad():
                features = self.model.encode_image(image_tensor)
        finally:
            self._to_cpu()

        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().flatten()

    def extract_text_embedding(self, text: str) -> np.ndarray:
        """Extract a normalized feature embedding from a text string.

        Args:
            text: Input text description.

        Returns:
            1-D NumPy array of shape (embedding_dim,) with L2-normalized
            CLIP text features.
        """
        tokens = self.tokenizer([text]).to(self.device)

        self._to_device()
        try:
            with torch.no_grad():
                features = self.model.encode_text(tokens)
        finally:
            self._to_cpu()

        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().flatten()

    def extract_batch_embeddings(
        self, images: list[Image.Image], batch_size: int = 32
    ) -> np.ndarray:
        """Extract embeddings for a batch of images.

        Args:
            images: List of PIL Images.
            batch_size: Number of images per inference batch.

        Returns:
            2-D NumPy array of shape (n_images, embedding_dim).
        """
        all_embeddings = []

        self._to_device()
        try:
            for start_idx in range(0, len(images), batch_size):
                batch = images[start_idx : start_idx + batch_size]
                tensors = torch.stack(
                    [self.preprocess(img) for img in batch]
                ).to(self.device)

                with torch.no_grad():
                    features = self.model.encode_image(tensors)

                features = features / features.norm(dim=-1, keepdim=True)
                all_embeddings.append(features.cpu().numpy())
        finally:
            self._to_cpu()

        return np.concatenate(all_embeddings, axis=0)

    def compute_similarity(
        self, image_embedding: np.ndarray, text_embedding: np.ndarray
    ) -> float:
        """Compute cosine similarity between an image and text embedding.

        Both inputs are assumed to be L2-normalized already.

        Args:
            image_embedding: 1-D image feature vector.
            text_embedding: 1-D text feature vector.

        Returns:
            Cosine similarity score in [-1, 1].
        """
        return float(np.dot(image_embedding, text_embedding))
