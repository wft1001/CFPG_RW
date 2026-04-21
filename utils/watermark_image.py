import numpy as np
from PIL import Image
from typing import List, Tuple


def load_watermark_bits(txt_path: str) -> np.ndarray:
    """
    Load unified 1024-bit watermark from text file.
    Handles both 'one bit per line' and 'all bits on one line' formats.
    Returns numpy array of shape (1024,), dtype uint8.
    Raises ValueError if length != 1024.
    """
    with open(txt_path, 'r') as f:
        content = f.read()
    bits_str = ''.join(c for c in content if c in ('0', '1'))
    if len(bits_str) != 1024:
        raise ValueError(f"Expected 1024 bits, got {len(bits_str)} in {txt_path}")
    return np.array([int(c) for c in bits_str], dtype=np.uint8)


def load_watermark_image(path: str, size: Tuple[int, int] = (16, 16)) -> np.ndarray:
    """Load a watermark image and return a binary matrix (0=black, 1=white)."""
    img = Image.open(path).convert('L').resize(size)
    arr = np.array(img)
    # binarize: >127 -> white , 1, otherwise black , 0
    binary = (arr > 127).astype(np.uint8)
    return binary


def load_watermark_image_standard(img_path: str) -> np.ndarray:
    """
    Load unified 32x32 binary watermark image.
    Returns numpy array of shape (32, 32), values 0 or 1, dtype uint8.
    Raises ValueError if shape is not (32, 32).
    """
    img = np.array(Image.open(img_path).convert('L'))
    img_bin = (img > 127).astype(np.uint8)
    if img_bin.shape != (32, 32):
        raise ValueError(f"Expected (32, 32) image, got {img_bin.shape}")
    return img_bin


def bits_to_image(bits: np.ndarray, shape=(32, 32)) -> np.ndarray:
    """Reshape 1D bit array to 2D image. Inverse of image_to_bits."""
    return bits.reshape(shape).astype(np.uint8)


def image_to_bits(img: np.ndarray) -> np.ndarray:
    """Flatten 2D binary image to 1D bit array."""
    return img.flatten().astype(np.uint8)


def image_to_binary(image: np.ndarray) -> List[int]:
    """Flatten a 2D binary image matrix to a 1D list of 0/1 values."""
    return image.flatten().tolist()


def binary_to_image(bits: List[int], width: int, height: int) -> np.ndarray:
    """Reconstruct a 2D binary image matrix from a 1D list of 0/1 values."""
    arr = np.array(bits[:width * height], dtype=np.uint8)
    return arr.reshape(height, width)


def save_watermark_image(image: np.ndarray, path: str):
    """Save a binary (0/1) matrix as an 8-bit grayscale image (0/255)."""
    from utils.data_utils import ensure_dir_exists
    import os
    ensure_dir_exists(os.path.dirname(path))
    # 0/1 -> 0/255
    img_data = (image * 255).astype(np.uint8)
    img = Image.fromarray(img_data, mode='L')
    img.save(path)
