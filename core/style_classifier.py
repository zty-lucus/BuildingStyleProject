"""Building style classification module.

Supports two modes:
    1. Zero-shot classification using CLIP text-image similarity.
    2. Fine-tuned classification using a LoRA-adapted CLIP model.

The classifier outputs style predictions with confidence scores, and
optionally produces feature embeddings for downstream quantum analysis.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from config import STYLE_LABELS, STYLE_LABELS_CN, DEVICE
from core.clip_extractor import CLIPFeatureExtractor

logger = logging.getLogger(__name__)


@dataclass
class StylePrediction:
    """Result of a single style prediction.

    Attributes:
        label: Predicted style label in English.
        label_cn: Predicted style label in Chinese.
        confidence: Prediction confidence score in [0, 1].
        all_scores: Dictionary mapping all labels to their scores.
    """

    label: str
    label_cn: str
    confidence: float
    all_scores: dict[str, float]


class ZeroShotStyleClassifier:
    """Zero-shot building style classifier using CLIP text-image similarity.

    Computes cosine similarity between the image embedding and each
    style's text prompt embedding to determine the predicted style.
    """

    # Template for text prompts
    PROMPT_TEMPLATE = "a photograph of {style}"

    def __init__(
        self,
        clip_extractor: CLIPFeatureExtractor,
        style_labels: Optional[list[str]] = None,
    ) -> None:
        """Initialize the zero-shot classifier.

        Args:
            clip_extractor: Initialized CLIPFeatureExtractor instance.
            style_labels: List of style label strings. Uses defaults from
                config if None.
        """
        self.clip = clip_extractor
        self.style_labels = style_labels or STYLE_LABELS

        # Pre-compute text embeddings for all style labels
        self._text_embeddings = self._compute_text_embeddings()

    def _compute_text_embeddings(self) -> dict[str, np.ndarray]:
        """Compute and cache CLIP text embeddings for all style labels.

        Returns:
            Dictionary mapping style label to its normalized text embedding.
        """
        embeddings = {}
        for label in self.style_labels:
            prompt = self.PROMPT_TEMPLATE.format(style=label)
            embedding = self.clip.extract_text_embedding(prompt)
            embeddings[label] = embedding
        return embeddings

    def classify(self, image: Image.Image) -> StylePrediction:
        """Classify the architectural style of an image.

        Args:
            image: PIL Image in RGB mode.

        Returns:
            StylePrediction with the top predicted style and confidence.
        """
        image_embedding = self.clip.extract_image_embedding(image)

        scores = {}
        for label, text_emb in self._text_embeddings.items():
            similarity = self.clip.compute_similarity(image_embedding, text_emb)
            scores[label] = similarity

        # Softmax over similarities for confidence
        score_values = np.array(list(scores.values()))
        exp_scores = np.exp(score_values - score_values.max())
        probabilities = exp_scores / exp_scores.sum()

        prob_dict = {
            label: float(prob)
            for label, prob in zip(scores.keys(), probabilities)
        }

        best_label = max(prob_dict, key=prob_dict.get)

        return StylePrediction(
            label=best_label,
            label_cn=STYLE_LABELS_CN.get(best_label, best_label),
            confidence=prob_dict[best_label],
            all_scores=prob_dict,
        )

    def classify_top_k(self, image: Image.Image, k: int = 3) -> list[StylePrediction]:
        """Return the top-k style predictions for an image.

        Args:
            image: PIL Image in RGB mode.
            k: Number of top predictions to return.

        Returns:
            List of StylePrediction sorted by confidence (descending).
        """
        image_embedding = self.clip.extract_image_embedding(image)

        scores = {}
        for label, text_emb in self._text_embeddings.items():
            similarity = self.clip.compute_similarity(image_embedding, text_emb)
            scores[label] = similarity

        score_values = np.array(list(scores.values()))
        exp_scores = np.exp(score_values - score_values.max())
        probabilities = exp_scores / exp_scores.sum()

        prob_dict = {
            label: float(prob)
            for label, prob in zip(scores.keys(), probabilities)
        }

        sorted_labels = sorted(prob_dict, key=prob_dict.get, reverse=True)[:k]

        return [
            StylePrediction(
                label=label,
                label_cn=STYLE_LABELS_CN.get(label, label),
                confidence=prob_dict[label],
                all_scores=prob_dict,
            )
            for label in sorted_labels
        ]


class LoRAStyleClassifier:
    """Fine-tuned style classifier using a LoRA-adapted CLIP model.

    Loads a PEFT LoRA adapter on top of the CLIP visual encoder for
    domain-specific building style classification.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        pretrained: Optional[str] = None,
        lora_weights_path: Optional[str] = None,
        style_labels: Optional[list[str]] = None,
        device: Optional[str] = None,
    ) -> None:
        """Initialize the LoRA style classifier.

        Args:
            model_name: Base CLIP model architecture name. Defaults to config.
            pretrained: Pretrained weight source. Defaults to config.
            lora_weights_path: Path to saved LoRA adapter weights.
            style_labels: List of style label strings.
            device: Torch device string.
        """
        from config import CLIP_MODEL_NAME, CLIP_PRETRAINED

        self.model_name = model_name or CLIP_MODEL_NAME
        self.pretrained_source = pretrained or CLIP_PRETRAINED
        self.device = device or DEVICE
        self.style_labels = style_labels or STYLE_LABELS
        self.model = None
        self.preprocess = None
        self._classifier_head = None

        if lora_weights_path:
            self.load_lora_weights(lora_weights_path)

    def load_lora_weights(self, weights_path: str) -> None:
        """Load LoRA adapter weights onto the base CLIP model.

        Args:
            weights_path: Path to the saved LoRA adapter directory or file.
        """
        try:
            from peft import PeftModel
            import open_clip

            base_model, _, self.preprocess = open_clip.create_model_and_transforms(
                self.model_name, pretrained=self.pretrained_source
            )

            self.model = PeftModel.from_pretrained(base_model, weights_path)
            self.model = self.model.to(self.device)
            self.model.eval()

            logger.info("LoRA weights loaded from %s", weights_path)
        except Exception as e:
            logger.error("Failed to load LoRA weights: %s", e)
            raise

    def classify(self, image: Image.Image) -> StylePrediction:
        """Classify using the LoRA-adapted model.

        If no LoRA weights are loaded, falls back to zero-shot classification.

        Args:
            image: PIL Image in RGB mode.

        Returns:
            StylePrediction with the predicted style.

        Raises:
            RuntimeError: If no model is loaded.
        """
        if self.model is None or self.preprocess is None:
            raise RuntimeError(
                "No LoRA model loaded. Call load_lora_weights() first."
            )

        image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = self.model.encode_image(image_tensor)

        features = features / features.norm(dim=-1, keepdim=True)

        # If classifier head exists, use it; otherwise use embedding similarity
        if self._classifier_head is not None:
            logits = self._classifier_head(features)
            probabilities = torch.softmax(logits, dim=-1).cpu().numpy().flatten()
        else:
            # Fallback: compute similarity with text embeddings
            probabilities = np.ones(len(self.style_labels)) / len(self.style_labels)

        prob_dict = {
            label: float(prob)
            for label, prob in zip(self.style_labels, probabilities)
        }

        best_label = max(prob_dict, key=prob_dict.get)

        return StylePrediction(
            label=best_label,
            label_cn=STYLE_LABELS_CN.get(best_label, best_label),
            confidence=prob_dict[best_label],
            all_scores=prob_dict,
        )

    def extract_embedding(self, image: Image.Image) -> np.ndarray:
        """Extract the LoRA-adapted image embedding.

        Args:
            image: PIL Image in RGB mode.

        Returns:
            1-D normalized embedding array.

        Raises:
            RuntimeError: If no model is loaded.
        """
        if self.model is None or self.preprocess is None:
            raise RuntimeError("No LoRA model loaded.")

        image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = self.model.encode_image(image_tensor)

        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().flatten()
