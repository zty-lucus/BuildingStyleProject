"""Explainability module: edge detection and saliency heatmap visualization.

Provides Canny edge detection and Gaussian-blurred saliency heatmaps
for building style analysis visual explanations.
"""

import os
from typing import Optional

import cv2
import numpy as np

from config import IMAGE_DIR, OUTPUT_DIR


def generate_edge_map(gray_image: np.ndarray) -> np.ndarray:
    """Generate a Canny edge map from a grayscale image.

    Args:
        gray_image: Single-channel grayscale image as a NumPy array.

    Returns:
        Binary edge map from Canny detection.
    """
    return cv2.Canny(gray_image, 100, 200)


def generate_saliency_heatmap(
    edge_map: np.ndarray,
    blur_kernel: tuple[int, int] = (51, 51),
) -> np.ndarray:
    """Generate a saliency heatmap by Gaussian-blurring an edge map.

    Args:
        edge_map: Binary edge map (single channel).
        blur_kernel: Size of the Gaussian blur kernel.

    Returns:
        Normalized uint8 saliency heatmap (single channel, 0-255).
    """
    blurred = cv2.GaussianBlur(edge_map, blur_kernel, 0)
    normalized = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX)
    return np.uint8(normalized)


def overlay_heatmap_on_image(
    rgb_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.65,
    beta: float = 0.35,
) -> np.ndarray:
    """Overlay a JET-colored heatmap onto an RGB image.

    Args:
        rgb_image: Original image in RGB format.
        heatmap: Single-channel heatmap (uint8).
        alpha: Weight for the original image.
        beta: Weight for the heatmap overlay.

    Returns:
        Blended RGB image with heatmap overlay.
    """
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb_image, alpha, heatmap_rgb, beta, 0)


def process_single_image(
    image_path: str,
    output_dir: str,
) -> Optional[dict[str, str]]:
    """Run the full explainability pipeline on a single image.

    Generates edge map, saliency heatmap, and overlay, saving all three
    to the output directory.

    Args:
        image_path: Path to the input image file.
        output_dir: Directory to save output images.

    Returns:
        Dictionary mapping output type to file path, or None if the
        image could not be read.
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"Cannot read image: {image_path}")
        return None

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    edges = generate_edge_map(gray)
    heatmap = generate_saliency_heatmap(edges)
    overlay = overlay_heatmap_on_image(img_rgb, heatmap)

    name = os.path.splitext(os.path.basename(image_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    paths = {}

    edge_path = os.path.join(output_dir, f"{name}_edge.jpg")
    cv2.imwrite(edge_path, edges)
    paths["edge"] = edge_path

    heatmap_path = os.path.join(output_dir, f"{name}_heatmap.jpg")
    heatmap_bgr = cv2.cvtColor(
        cv2.applyColorMap(heatmap, cv2.COLORMAP_JET),
        cv2.COLOR_RGB2BGR,
    )
    cv2.imwrite(heatmap_path, heatmap_bgr)
    paths["heatmap"] = heatmap_path

    overlay_path = os.path.join(output_dir, f"{name}_overlay.jpg")
    cv2.imwrite(overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    paths["overlay"] = overlay_path

    return paths


def batch_process(
    image_names: list[str],
    image_dir: str = IMAGE_DIR,
    output_dir: str = OUTPUT_DIR,
) -> None:
    """Process a batch of images for explainability visualization.

    Args:
        image_names: List of image filenames to process.
        image_dir: Directory containing source images.
        output_dir: Directory for output images.
    """
    for image_name in image_names:
        image_path = os.path.join(image_dir, image_name)
        result = process_single_image(image_path, output_dir)
        if result:
            print(f"{image_name} processed successfully")


if __name__ == "__main__":
    sample_images = [
        "gothic1.jpg",
        "baroque1.jpg",
        "modern1.jpg",
        "80104_sam.png",
        "80126_sam.png",
        "80175_sam.png",
    ]
    batch_process(sample_images)
    print("All images processed")
