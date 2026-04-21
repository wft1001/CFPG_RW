# watermark_utils.py
# Watermark management: loading, grouping, and mapping , adaptive watermark length

import os
import math
from typing import List, Optional
from config import WATERMARK_PATH, PARAMS


# ==========================================
# WatermarkManager class
# ==========================================

class WatermarkManager:
    """
    Manages watermark loading, storage, and access with adaptive-length support.

    Attributes:
        watermark_bits (str): Binary watermark sequence string.
        watermark_length (int): Total watermark length in bits.
        num_groups (int): Number of groups (= ceil(watermark_length / bits_per_group)).
        bits_per_group (int): Bits embedded per vertex.
    """

    def __init__(self, watermark_path: str = None):
        self.watermark_bits: Optional[str] = None
        self.watermark_length: int = 0
        self.bits_per_group: int = PARAMS.k

        if watermark_path is not None or WATERMARK_PATH:
            self.load_watermark(watermark_path)

    def load_watermark(self, watermark_path: str = None) -> str:
        """
        Load the watermark sequence from a file.

        Detects length automatically and adjusts grouping parameters.
        If the length is not divisible by num_groups, pads with '0' bits.

        Args:
            watermark_path: Path to the watermark file. Defaults to config path.

        Returns:
            Binary watermark string.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file contains characters other than '0'/'1'.
        """
        if watermark_path is None:
            watermark_path = WATERMARK_PATH

        try:
            with open(watermark_path, 'r', encoding='utf-8') as f:
                content = f.read()

            watermark_bits = ''.join(content.split())

            if not all(c in '01' for c in watermark_bits):
                raise ValueError("Watermark file must contain only '0' and '1' characters")

            self.num_groups = math.ceil(len(watermark_bits) / self.bits_per_group)

            remainder = len(watermark_bits) % self.num_groups
            if remainder != 0:
                padding_bits = self.num_groups - remainder
                watermark_bits = watermark_bits + '0' * padding_bits
                original_length = len(watermark_bits) - padding_bits
                print(f"[Warning] Watermark length {original_length} is not divisible by num_groups {self.num_groups}")
                print(f"          Padded with {padding_bits} '0' bit(s) to reach length {len(watermark_bits)}")

            self.watermark_bits = watermark_bits
            self.watermark_length = len(watermark_bits)

            print(f"[Watermark loaded] from {watermark_path}")
            print(f"  Length:       {self.watermark_length} bits")
            print(f"  Bits/vertex:  {self.bits_per_group}")
            print(f"  Groups:       {self.num_groups} (= ceil({self.watermark_length}/{self.bits_per_group}))")

            return watermark_bits

        except FileNotFoundError:
            raise FileNotFoundError(
                f"[Error] Watermark file not found: {watermark_path}\n"
                f"        Please create a binary watermark file (containing only 0s and 1s)"
            ) from None

    def get_watermark_sequence(self) -> str:
        """Return the full watermark bit string.

        Raises:
            ValueError: If the watermark has not been loaded yet.
        """
        if self.watermark_bits is None:
            raise ValueError("[Error] Watermark not loaded. Call load_watermark() first.")
        return self.watermark_bits

    def get_watermark_block(self, block_index: int) -> str:
        """Return the binary string for the given block index.

        Args:
            block_index: Index in [0, num_groups).

        Raises:
            IndexError: If block_index is out of range.
            ValueError: If the watermark has not been loaded.
        """
        if not (0 <= block_index < self.num_groups):
            raise IndexError(f"Block index {block_index} out of range [0, {self.num_groups - 1}]")
        if self.watermark_bits is None:
            raise ValueError("[Error] Watermark not loaded")

        start_bit = block_index * self.bits_per_group
        end_bit = start_bit + self.bits_per_group
        return self.watermark_bits[start_bit:end_bit]

    def get_watermark_value(self, block_index: int) -> int:
        """Return the integer value of the given watermark block.

        Args:
            block_index: Block index.

        Returns:
            Integer value of the block's binary string.
        """
        block_bits = self.get_watermark_block(block_index)
        return int(block_bits, 2)

    def hash_to_group_index(self, i_big: int, j_big: int) -> int:
        """Map a coarse-cell index (i_big, j_big) to a watermark group index.

        Uses a Fibonacci-hashing-inspired scheme (golden-ratio step sizes) to
        achieve near-uniform spatial distribution across the 2-D grid and
        eliminate stripe artifacts.

        Args:
            i_big: Angular coarse-cell index.
            j_big: Radial coarse-cell index.

        Returns:
            Group index in [0, num_groups).
        """
        # Step sizes near 128 * 0.618 and 128 * 0.382 , odd integers
        STEP_I = 79
        STEP_J = 49
        SECRET_OFFSET = 2026

        hash_val = i_big * STEP_I + j_big * STEP_J + SECRET_OFFSET
        return hash_val % self.num_groups


# ==========================================
# Global singleton instance
# ==========================================

_watermark_manager: Optional[WatermarkManager] = None


def _get_watermark_manager() -> WatermarkManager:
    """Return the global WatermarkManager singleton, creating it if needed."""
    global _watermark_manager
    if _watermark_manager is None:
        _watermark_manager = WatermarkManager()
        _watermark_manager.load_watermark()
    return _watermark_manager


# ==========================================
# Backward-compatible API
# ==========================================

def load_watermark_sequence(watermark_path: str = None) -> str:
    """Load and return the watermark sequence (backward-compatible wrapper)."""
    manager = _get_watermark_manager()
    return manager.load_watermark(watermark_path)


def get_watermark_sequence() -> str:
    """Return the global watermark sequence (backward-compatible wrapper)."""
    manager = _get_watermark_manager()
    return manager.get_watermark_sequence()


def get_watermark_block(block_index: int) -> str:
    """Return the binary string for the given block (backward-compatible wrapper)."""
    manager = _get_watermark_manager()
    return manager.get_watermark_block(block_index)


def get_watermark_value(block_index: int) -> int:
    """Return the integer value for the given block (backward-compatible wrapper)."""
    manager = _get_watermark_manager()
    return manager.get_watermark_value(block_index)


def hash_to_group_index(i_big: int, j_big: int) -> int:
    """Map coarse-cell index to watermark group index (backward-compatible wrapper)."""
    manager = _get_watermark_manager()
    return manager.hash_to_group_index(i_big, j_big)


# ==========================================
# Bit conversion helpers
# ==========================================

def bits_to_string(bits: List[int]) -> str:
    """Convert a list of bits to a binary string.

    Example: [1, 0, 1, 0] -> '1010'
    """
    return ''.join(str(b) for b in bits)


def string_to_bits(bit_string: str) -> List[int]:
    """Convert a binary string to a list of ints.

    Example: '1010' -> [1, 0, 1, 0]
    """
    return [int(c) for c in bit_string]


def value_to_bits(value: int, num_bits: int = 8) -> List[int]:
    """Convert an integer to a fixed-length bit list.

    Args:
        value: Integer value (e.g. 170).
        num_bits: Number of bits (default 8).

    Returns:
        List of 0/1 integers in MSB-first order.
    """
    binary_str = format(value, f'0{num_bits}b')
    return [int(c) for c in binary_str]


def bits_to_value(bits: List[int]) -> int:
    """Convert a bit list to an integer.

    Example: [1, 0, 1, 0, 1, 0, 1, 0] -> 170
    """
    return int(''.join(str(b) for b in bits), 2)
