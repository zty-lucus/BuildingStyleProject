"""Explainability module for CLIP ViT models.

Uses attention map extraction instead of Grad-CAM, which is more reliable
for Vision Transformers. Captures Q and K from the last transformer block
via hooks and computes CLS-to-patch attention weights manually.

For open_clip ViT models, we hook into the last ResidualAttentionBlock.
"""

from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image


class GradCAMGenerator:
    """Generate attention-based heatmaps for CLIP ViT models.

    Hooks into the last transformer block to capture self-attention weights.
    Uses a pre-hook to save Q, K inputs and a post-hook to compute
    attention: softmax(Q @ K^T / sqrt(d)).

    The CLS token's attention distribution over spatial patches is used as
    the heatmap, showing which regions the model attends to.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: Optional[str] = None,
        model_name: str = "ViT-L-14-336",
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.model = model
        self.model.eval()

        self._attention_weights: Optional[torch.Tensor] = None
        self._q: Optional[torch.Tensor] = None
        self._k: Optional[torch.Tensor] = None
        self._num_heads: int = 12
        self._register_hooks()

    def _find_attention_layer(self) -> torch.nn.Module:
        """Find the last attention module in the CLIP visual encoder."""
        # open_clip ViT style
        try:
            visual = self.model.visual
            if hasattr(visual, "transformer"):
                last_block = visual.transformer.resblocks[-1]
                if hasattr(last_block, "attn"):
                    return last_block.attn
        except (AttributeError, IndexError):
            pass

        # HuggingFace transformers style
        try:
            vision_model = self.model.vision_model
            last_layer = vision_model.encoder.layers[-1]
            if hasattr(last_layer, "self_attn"):
                return last_layer.self_attn
        except (AttributeError, IndexError):
            pass

        raise AttributeError(
            "Cannot locate attention layer. "
            "The model architecture is not recognized."
        )

    def _register_hooks(self) -> None:
        """Register hooks to capture Q, K and compute attention weights.

        PyTorch's MultiheadAttention returns (output, None) by default
        (need_weights=False). We capture Q, K via a pre-hook and manually
        compute attention = softmax(Q @ K^T / sqrt(d)) in the post-hook.
        """
        try:
            attention_layer = self._find_attention_layer()
            self._num_heads = attention_layer.num_heads

            def pre_hook(module, inputs):
                # MultiheadAttention.forward(query, key, value, ...)
                if len(inputs) >= 2:
                    self._q = inputs[0].detach()
                    self._k = inputs[1].detach()

            def post_hook(module, inputs, output):
                if self._q is None or self._k is None:
                    self._attention_weights = None
                    return
                try:
                    q = self._q.float()  # (B, N, D)
                    k = self._k.float()  # (B, N, D)
                    head_dim = q.shape[-1] // self._num_heads
                    B, N, _ = q.shape
                    h = self._num_heads

                    # Reshape: (B, N, D) -> (B, h, N, d)
                    q = q.view(B, N, h, head_dim).transpose(1, 2)
                    k = k.view(B, N, h, head_dim).transpose(1, 2)

                    # Scaled dot-product attention
                    scale = head_dim ** -0.5
                    attn = (q @ k.transpose(-2, -1)) * scale  # (B, h, N, N)
                    attn = attn.softmax(dim=-1)

                    self._attention_weights = attn.detach()
                except Exception:
                    self._attention_weights = None
                finally:
                    self._q = None
                    self._k = None

            attention_layer.register_forward_pre_hook(pre_hook)
            attention_layer.register_forward_hook(post_hook)
        except AttributeError:
            pass  # Will fall back to activation-based method

    def generate(
        self,
        image: Image.Image,
        target_class_embedding: Optional[np.ndarray] = None,
        preprocess_fn=None,
        grid_size: Optional[tuple[int, int]] = None,
    ) -> np.ndarray:
        """Generate an attention/saliency heatmap for a single image.

        Args:
            image: Input PIL Image (RGB).
            target_class_embedding: Ignored (kept for API compatibility).
            preprocess_fn: CLIP preprocessing function.
            grid_size: Patch grid (H, W). If None, auto-detects.

        Returns:
            Heatmap as uint8 array (H, W) with values in [0, 255].
        """
        original_size = image.size  # (W, H)

        # Preprocess
        if preprocess_fn is not None:
            image_tensor = preprocess_fn(image).unsqueeze(0).to(self.device)
        else:
            image_tensor = self._basic_preprocess(image)

        # Forward pass (no backward needed for attention maps)
        self._attention_weights = None
        with torch.no_grad():
            features = self.model.encode_image(image_tensor)

        # Resolve grid_size
        if grid_size is None:
            try:
                from core.model_registry import get_patch_grid
                grid_size = get_patch_grid(self.model_name)
            except (ValueError, ImportError):
                grid_size = None

        # Try attention-based heatmap
        heatmap = None
        if self._attention_weights is not None:
            heatmap = self._attention_heatmap(self._attention_weights, grid_size)

        # Fallback: activation-based saliency
        if heatmap is None:
            heatmap = self._activation_saliency(image_tensor, grid_size)

        # Resize to original image dimensions
        heatmap = cv2.resize(heatmap, original_size)
        heatmap = np.uint8(255 * heatmap)

        return heatmap

    @staticmethod
    def _attention_heatmap(
        attn_weights: torch.Tensor,
        grid_size: Optional[tuple[int, int]] = None,
    ) -> Optional[np.ndarray]:
        """Compute heatmap from attention weights.

        Uses the CLS token's attention to all spatial patches.

        Args:
            attn_weights: Attention weight tensor, shape (B, heads, N, N).
                N includes CLS token + patch tokens.
            grid_size: Patch grid (grid_h, grid_w).

        Returns:
            Normalized heatmap in [0, 1], or None if computation fails.
        """
        if attn_weights is None or attn_weights.dim() != 4:
            return None

        try:
            # attn_weights: (B, heads, N, N)
            # Average across heads
            attn = attn_weights.mean(dim=1)  # (B, N, N)

            # CLS token (index 0) attention to all patches
            cls_attn = attn[0, 0, :]  # (N,)
            n_tokens = cls_attn.shape[0]

            # Remove CLS token self-attention
            if grid_size is not None:
                grid_h, grid_w = grid_size
                expected = grid_h * grid_w
                if n_tokens == expected + 1:
                    cls_attn = cls_attn[1:]  # Remove CLS token
                elif n_tokens != expected:
                    cls_attn = cls_attn[:expected]
                heatmap = cls_attn.reshape(grid_h, grid_w).cpu().numpy()
            else:
                # Auto-detect: try with and without CLS
                n_patches = n_tokens - 1
                spatial = int(np.sqrt(n_patches))
                if spatial * spatial == n_patches:
                    cls_attn = cls_attn[1:]
                else:
                    spatial = int(np.sqrt(n_tokens))
                    if spatial * spatial != n_tokens:
                        return None
                heatmap = cls_attn[:spatial * spatial].reshape(
                    spatial, spatial
                ).cpu().numpy()

            # Normalize to [0, 1]
            h_min, h_max = heatmap.min(), heatmap.max()
            if h_max - h_min > 1e-8:
                heatmap = (heatmap - h_min) / (h_max - h_min)
            else:
                return None

            return heatmap
        except Exception:
            return None

    @staticmethod
    def _activation_saliency(
        image_tensor: torch.Tensor,
        grid_size: Optional[tuple[int, int]] = None,
    ) -> np.ndarray:
        """Fallback: compute saliency from edge detection.

        Uses Canny edges as a proxy for visual importance when
        attention weights are not available.
        """
        img_np = image_tensor.squeeze().permute(1, 2, 0).cpu().numpy()
        img_np = ((img_np * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]) * 255)
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 100, 200).astype(np.float32) / 255.0
        heatmap = cv2.GaussianBlur(edges, (15, 15), 0)
        h_max = heatmap.max()
        if h_max > 0:
            heatmap = heatmap / h_max
        return heatmap

    def _basic_preprocess(
        self, image: Image.Image, image_size: int = 224
    ) -> torch.Tensor:
        """Basic image preprocessing when no CLIP preprocess is available."""
        image = image.resize((image_size, image_size))
        img_array = np.array(image).astype(np.float32) / 255.0
        img_array = (img_array - np.array([0.485, 0.456, 0.406])) / np.array(
            [0.229, 0.224, 0.225]
        )
        tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(self.device).float()


def overlay_gradcam_on_image(
    original_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Overlay a heatmap onto the original image.

    Args:
        original_image: Original PIL Image.
        heatmap: Heatmap (uint8, 0-255).
        alpha: Opacity of the heatmap overlay.
        colormap: OpenCV colormap constant.

    Returns:
        Blended RGB image as a NumPy array.
    """
    img_array = np.array(original_image)

    heatmap_color = cv2.applyColorMap(heatmap, colormap)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(img_array, 1 - alpha, heatmap_rgb, alpha, 0)
    return overlay
