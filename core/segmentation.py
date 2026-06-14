"""Segmentation backend abstraction module.

Provides a unified interface for building image segmentation with
multiple backends:

- **SAMBackend**: Meta's Segment Anything Model (automatic, no text prompt)
- **GroundingDINOBackend**: Grounding DINO via HuggingFace Transformers
  (text-prompted detection, optional SAM mask refinement)

All backends return a boolean mask of shape (H, W) compatible with
the existing SAM mask format.
"""

import logging
from abc import ABC, abstractmethod

import cv2
import numpy as np

from config import SAM_CHECKPOINT, DEVICE, SAM_MASK_MIN_AREA

logger = logging.getLogger(__name__)


class SegmentationBackend(ABC):
    """Abstract base class for segmentation backends."""

    @abstractmethod
    def segment(
        self, image: np.ndarray, prompt: str | None = None
    ) -> np.ndarray:
        """Segment the input image and return a binary mask.

        Args:
            image: RGB image as a NumPy array of shape (H, W, 3).
            prompt: Optional text prompt for text-guided segmentation.

        Returns:
            Boolean mask of shape (H, W). True for foreground pixels.
        """

    def segment_to_rgb(
        self,
        image: np.ndarray,
        prompt: str | None = None,
        bg_color: tuple[int, int, int] = (255, 255, 255),
    ) -> np.ndarray:
        """Segment and return the masked RGB image with background color.

        Args:
            image: RGB image as a NumPy array of shape (H, W, 3).
            prompt: Optional text prompt.
            bg_color: Background RGB color tuple.

        Returns:
            RGB image of shape (H, W, 3) with background replaced.
        """
        mask = self.segment(image, prompt)
        result = np.full_like(image, bg_color, dtype=np.uint8)
        result[mask] = image[mask]
        return result


class SAMBackend(SegmentationBackend):
    """Segment Anything Model (SAM) backend for automatic segmentation.

    Uses SamAutomaticMaskGenerator with a scoring heuristic to select
    the most likely building subject mask.
    """

    def __init__(
        self,
        checkpoint_path: str | None = None,
        device: str | None = None,
        model_type: str = "vit_b",
    ) -> None:
        """Initialize the SAM backend.

        Args:
            checkpoint_path: Path to SAM checkpoint file.
            device: Torch device string.
            model_type: SAM model variant ("vit_h", "vit_l", "vit_b").
        """
        from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

        self.device = device or DEVICE
        checkpoint = checkpoint_path or SAM_CHECKPOINT

        logger.info("Loading SAM model from %s", checkpoint)
        sam_model = sam_model_registry[model_type](checkpoint=checkpoint)
        sam_model.to(device=self.device)
        self.mask_generator = SamAutomaticMaskGenerator(sam_model)
        logger.info("SAM model loaded")

    def segment(
        self, image: np.ndarray, prompt: str | None = None
    ) -> np.ndarray:
        """Segment using SAM automatic mask generation.

        Args:
            image: RGB image (H, W, 3).
            prompt: Ignored (SAM does not use text prompts).

        Returns:
            Boolean mask (H, W) of the best-scoring building subject.
        """
        masks = self.mask_generator.generate(image)
        if not masks:
            logger.warning("SAM found no masks")
            return np.zeros(image.shape[:2], dtype=bool)

        best_mask = max(masks, key=lambda m: self._score_mask(m, image))
        return best_mask["segmentation"].astype(bool)

    @staticmethod
    def _score_mask(mask: dict, image: np.ndarray) -> float:
        """Score a SAM mask for likelihood of being a building subject.

        Evaluates based on area ratio, center position, sky color,
        contour shape, and top-region penalty.

        Args:
            mask: SAM mask dict with 'segmentation' and 'area' keys.
            image: RGB image (H, W, 3).

        Returns:
            Composite score in [0, 1].
        """
        image_height, image_width, _ = image.shape
        segmentation = mask["segmentation"]

        area_ratio = mask["area"] / (image_height * image_width)
        if area_ratio < SAM_MASK_MIN_AREA:
            return 0.0

        y_coords, x_coords = np.where(segmentation)
        if len(x_coords) == 0:
            return 0.0

        # Center position score
        center_x_ratio = x_coords.mean() / image_width
        center_y_ratio = y_coords.mean() / image_height
        center_score = 1.0 - (
            abs(center_x_ratio - 0.5) * 0.8
            + abs(center_y_ratio - 0.55) * 0.5
        )

        # Top-region penalty
        top_ratio = np.mean(y_coords < image_height * 0.08)
        top_score = 1.0 - top_ratio

        # Sky color filtering
        mask_pixels = image[segmentation]
        hsv_pixels = cv2.cvtColor(
            mask_pixels.reshape(-1, 1, 3).astype(np.uint8),
            cv2.COLOR_RGB2HSV,
        )
        hue_values = hsv_pixels[:, :, 0]
        saturation_values = hsv_pixels[:, :, 1]
        sky_ratio = np.mean(
            (hue_values > 90) & (hue_values < 140) & (saturation_values > 40)
        )
        sky_score = 1.0 - sky_ratio

        # Contour shape score
        mask_uint8 = segmentation.astype(np.uint8)
        contours, _ = cv2.findContours(
            mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            perimeter = cv2.arcLength(largest_contour, True)
            shape_score = min(perimeter / (image_height + image_width), 1.0)
        else:
            shape_score = 0.0

        return (
            area_ratio * 0.25
            + center_score * 0.15
            + sky_score * 0.25
            + shape_score * 0.20
            + top_score * 0.15
        )


class GroundingDINOBackend(SegmentationBackend):
    """Grounding DINO backend for text-prompted segmentation.

    Uses HuggingFace Transformers AutoModelForZeroShotObjectDetection.
    Optionally refines detected bounding boxes with SAM masks.
    """

    def __init__(
        self,
        model_name: str = "IDEA-Research/grounding-dino-base",
        device: str | None = None,
        sam_checkpoint_path: str | None = None,
    ) -> None:
        """Initialize the Grounding DINO backend.

        Args:
            model_name: HuggingFace model ID for Grounding DINO.
            device: Torch device string.
            sam_checkpoint_path: Optional SAM checkpoint for mask refinement.
                If None, detected boxes are filled as rectangles.
        """
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = device or DEVICE
        self._sam_predictor = None

        logger.info("Loading Grounding DINO: %s", model_name)
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_name
        ).to(self.device)
        self.model.eval()
        logger.info("Grounding DINO loaded")

        # Optional SAM refinement
        if sam_checkpoint_path:
            try:
                from segment_anything import sam_model_registry, SamPredictor

                sam = sam_model_registry["vit_b"](
                    checkpoint=sam_checkpoint_path
                )
                sam.to(device=self.device)
                self._sam_predictor = SamPredictor(sam)
                logger.info("SAM refinement enabled")
            except Exception as e:
                logger.warning("SAM refinement unavailable: %s", e)

    def segment(
        self, image: np.ndarray, prompt: str | None = None
    ) -> np.ndarray:
        """Segment using Grounding DINO with a text prompt.

        Args:
            image: RGB image (H, W, 3).
            prompt: Text description of the target object (e.g. "building").

        Returns:
            Boolean mask (H, W) of detected objects.

        Raises:
            ValueError: If no prompt is provided.
        """
        if not prompt:
            prompt = "building"

        h, w = image.shape[:2]

        # Run Grounding DINO detection
        inputs = self.processor(
            images=image, text=prompt, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        # Post-process to get boxes
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            box_threshold=0.3,
            text_threshold=0.25,
            target_sizes=[(h, w)],
        )[0]

        boxes = results["boxes"].cpu().numpy()  # (N, 4) in xyxy format

        if len(boxes) == 0:
            logger.warning("Grounding DINO found no objects for: %s", prompt)
            return np.zeros((h, w), dtype=bool)

        # If SAM is available, refine boxes to masks
        if self._sam_predictor is not None:
            return self._refine_with_sam(image, boxes)

        # Fallback: fill boxes as rectangles
        mask = np.zeros((h, w), dtype=bool)
        for box in boxes:
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            mask[y1:y2, x1:x2] = True
        return mask

    def _refine_with_sam(
        self, image: np.ndarray, boxes: np.ndarray
    ) -> np.ndarray:
        """Refine detected boxes with SAM masks.

        Args:
            image: RGB image (H, W, 3).
            boxes: Bounding boxes in xyxy format (N, 4).

        Returns:
            Combined boolean mask (H, W).
        """
        import torch

        self._sam_predictor.set_image(image)

        h, w = image.shape[:2]
        combined_mask = np.zeros((h, w), dtype=bool)

        for box in boxes:
            box_array = box.reshape(1, 4)
            masks, scores, _ = self._sam_predictor.predict(
                box=box_array,
                multimask_output=True,
            )
            # Take the highest-scoring mask
            best_idx = scores.argmax()
            combined_mask |= masks[best_idx].astype(bool)

        return combined_mask


def create_segmentation_backend(
    backend_name: str = "sam", **kwargs
) -> SegmentationBackend:
    """Factory function to create a segmentation backend.

    Args:
        backend_name: "sam" or "grounding_dino".
        **kwargs: Additional arguments passed to the backend constructor.

    Returns:
        An initialized SegmentationBackend instance.

    Raises:
        ValueError: If backend_name is unknown.
    """
    from config import GROUNDING_DINO_MODEL, SAM_CHECKPOINT

    if backend_name == "sam":
        return SAMBackend(
            checkpoint_path=kwargs.get("checkpoint_path", SAM_CHECKPOINT),
            device=kwargs.get("device", DEVICE),
        )
    elif backend_name == "grounding_dino":
        return GroundingDINOBackend(
            model_name=kwargs.get("model_name", GROUNDING_DINO_MODEL),
            device=kwargs.get("device", DEVICE),
            sam_checkpoint_path=kwargs.get("sam_checkpoint_path", SAM_CHECKPOINT),
        )
    else:
        raise ValueError(
            f"Unknown segmentation backend: '{backend_name}'. "
            f"Choose 'sam' or 'grounding_dino'."
        )
