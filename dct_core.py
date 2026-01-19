"""
DCT Core Module - Frequency Domain Steganography
=================================================
This module contains the core DCT operations used in JPEG compression pipeline.
Each function performs a single operation for easy explanation.
"""

import cv2
import numpy as np

# --- JPEG QUANTIZATION TABLE (Luminance) ---
# Standard luminance quantization table used in JPEG compression
QUANT_TABLE = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]
], dtype=np.float32)


# =============================================================================
# FORWARD PIPELINE (Encoding)
# =============================================================================

def level_shift(block):
    """
    Level Shift: Shifts pixel values from [0,255] to [-128,127] range.
    
    This step is performed before DCT because DCT works better with
    zero-centered data.
    
    Args:
        block: 8x8 numpy array (values 0-255)
    Returns:
        8x8 numpy array (values -128 to 127)
    """
    return np.float32(block) - 128


def apply_dct(block):
    """
    DCT (Discrete Cosine Transform): Spatial domain -> Frequency domain.
    
    Top-left corner (DC) represents low frequencies,
    bottom-right corner represents high frequencies.
    
    Args:
        block: 8x8 level-shifted numpy array
    Returns:
        8x8 DCT coefficients
    """
    return cv2.dct(block)


def quantize(dct_block):
    """
    Quantization: Divides DCT coefficients by quantization table and rounds.
    
    This step causes information loss - high frequencies (details) are lost.
    This is where the main JPEG compression loss occurs.
    
    Args:
        dct_block: 8x8 DCT coefficients
    Returns:
        8x8 quantized integer coefficients
    """
    return np.round(dct_block / QUANT_TABLE)


# =============================================================================
# REVERSE PIPELINE (Decoding)
# =============================================================================

def dequantize(quant_block):
    """
    Dequantization: Returns quantized coefficients to original scale.
    
    Multiplies by quantization table. However, due to rounding,
    original DCT values cannot be fully recovered (lossy).
    
    Args:
        quant_block: 8x8 quantized coefficients
    Returns:
        8x8 dequantized DCT coefficients
    """
    return quant_block * QUANT_TABLE


def apply_idct(dct_block):
    """
    IDCT (Inverse DCT): Frequency domain -> Spatial domain.
    
    Applies the inverse of DCT, converts frequency coefficients to pixel values.
    
    Args:
        dct_block: 8x8 DCT (or dequantized) coefficients
    Returns:
        8x8 spatial domain values
    """
    return cv2.idct(dct_block)


def reverse_level_shift(block):
    """
    Reverse Level Shift: Returns values from [-128,127] to [0,255] range.
    
    Also clips values to 0-255 range and converts to uint8.
    
    Args:
        block: 8x8 numpy array (values -128 to 127)
    Returns:
        8x8 numpy array (uint8 values 0-255)
    """
    return np.clip(block + 128, 0, 255).astype(np.uint8)


# =============================================================================
# COMBINED OPERATIONS (Convenience functions)
# =============================================================================

def encode_block(raw_block):
    """
    Full encoding pipeline: Raw block -> Quantized coefficients
    
    Steps: Level Shift -> DCT -> Quantization
    """
    shifted = level_shift(raw_block)
    dct = apply_dct(shifted)
    quantized = quantize(dct)
    return quantized


def decode_block(quant_block):
    """
    Full decoding pipeline: Quantized coefficients -> Reconstructed block
    
    Steps: Dequantization -> IDCT -> Reverse Level Shift
    """
    dequantized = dequantize(quant_block)
    idct = apply_idct(dequantized)
    reconstructed = reverse_level_shift(idct)
    return reconstructed


# =============================================================================
# STEGANOGRAPHY HELPERS
# =============================================================================

def embed_bit(quant_block, row, col, bit):
    """
    Embeds a bit into a DCT coefficient using LSB (Least Significant Bit).
    
    JSteg algorithm: Modifies the least significant bit of the coefficient.
    
    Args:
        quant_block: 8x8 quantized coefficients
        row, col: Target coefficient position (0-7)
        bit: Bit to embed (0 or 1)
    Returns:
        Modified quantized block
    """
    modified = quant_block.copy()
    current_value = int(modified[row, col])
    
    # LSB modification
    current_lsb = abs(current_value) % 2
    
    if current_lsb != bit:
        # If bit is different, change value by ±1
        if current_value > 0:
            modified[row, col] = current_value - 1 if current_lsb == 1 else current_value + 1
        elif current_value < 0:
            modified[row, col] = current_value + 1 if current_lsb == 1 else current_value - 1
        # If current_value == 0, we don't modify (JSteg skips zeros)
    
    return modified


def extract_bit(quant_block, row, col):
    """
    Extracts a bit from a DCT coefficient using LSB.
    
    Args:
        quant_block: 8x8 quantized coefficients
        row, col: Target coefficient position (0-7)
    Returns:
        Extracted bit (0 or 1)
    """
    value = int(quant_block[row, col])
    return abs(value) % 2
