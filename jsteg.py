"""
JSTEG Steganography Module
==========================
Implements the JSTEG algorithm for embedding and extracting messages
in the DCT coefficients of images.
"""

import numpy as np
import cv2
from dct_core import encode_block, decode_block


# =============================================================================
# BIT CONVERSION UTILITIES
# =============================================================================

def text_to_bits(text: str) -> list[int]:
    """
    Converts text to a list of bits with a 32-bit length prefix.
    Format: [32-bit length][UTF-8 encoded message bits]
    """
    text_bytes = text.encode('utf-8')
    length = len(text_bytes)
    
    # 32-bit length prefix
    length_bits = [(length >> (31 - i)) & 1 for i in range(32)]
    
    # Message bits
    message_bits = []
    for byte in text_bytes:
        for i in range(8):
            message_bits.append((byte >> (7 - i)) & 1)
    
    return length_bits + message_bits


def bits_to_text(bits: list[int]) -> str:
    """
    Converts a list of bits back to text.
    Expects format: [32-bit length][message bits]
    """
    if len(bits) < 32:
        raise ValueError("No hidden message found in this image")
    
    # Extract length from first 32 bits
    length = 0
    for i in range(32):
        length = (length << 1) | bits[i]
    
    # Sanity check: if length is unreasonably large, image has no valid message
    max_reasonable_length = len(bits) // 8
    if length > max_reasonable_length or length > 1_000_000:
        raise ValueError("No valid hidden message found. This image may not contain embedded data.")
    
    if length == 0:
        return ""
    
    # Extract message bytes
    message_bits = bits[32:32 + length * 8]
    if len(message_bits) < length * 8:
        raise ValueError("Message appears corrupted. The image may have been modified or saved as JPEG.")
    
    text_bytes = bytearray()
    for i in range(0, len(message_bits), 8):
        byte = 0
        for j in range(8):
            byte = (byte << 1) | message_bits[i + j]
        text_bytes.append(byte)
    
    try:
        return text_bytes.decode('utf-8')
    except UnicodeDecodeError:
        raise ValueError("Message decoding failed. Wrong password or corrupted data.")


# =============================================================================
# ERROR CORRECTION - BIT REPETITION
# =============================================================================

# Number of times each bit is repeated for error correction
# Higher values = more error tolerance but less capacity
REPETITION_COUNT = 3


def apply_repetition_encoding(bits: list[int]) -> list[int]:
    """
    Applies repetition encoding - each bit is repeated REPETITION_COUNT times.
    This provides error tolerance against JPEG recompression.
    """
    encoded = []
    for bit in bits:
        encoded.extend([bit] * REPETITION_COUNT)
    return encoded


def apply_majority_voting(encoded_bits: list[int]) -> list[int]:
    """
    Decodes repetition-encoded bits using majority voting.
    For every REPETITION_COUNT bits, outputs the majority value.
    """
    decoded = []
    for i in range(0, len(encoded_bits), REPETITION_COUNT):
        chunk = encoded_bits[i:i + REPETITION_COUNT]
        if len(chunk) < REPETITION_COUNT:
            break
        # Majority vote
        ones = sum(chunk)
        decoded.append(1 if ones > REPETITION_COUNT // 2 else 0)
    return decoded


# =============================================================================
# JSTEG COEFFICIENT SELECTION
# =============================================================================

def is_embeddable(value: int) -> bool:
    """
    Checks if a coefficient is suitable for embedding.
    JSTEG rules: Skip DC coefficient, zeros, and ones.
    """
    return value not in (0, 1, -1)


def get_embeddable_positions(quant_block: np.ndarray) -> list[tuple[int, int]]:
    """
    Returns list of (row, col) positions suitable for embedding in zigzag order.
    Skips position (0,0) which is the DC coefficient.
    """
    # Zigzag order for 8x8 block (excluding DC at position 0)
    zigzag_indices = [
        (0,1), (1,0), (2,0), (1,1), (0,2), (0,3), (1,2), (2,1),
        (3,0), (4,0), (3,1), (2,2), (1,3), (0,4), (0,5), (1,4),
        (2,3), (3,2), (4,1), (5,0), (6,0), (5,1), (4,2), (3,3),
        (2,4), (1,5), (0,6), (0,7), (1,6), (2,5), (3,4), (4,3),
        (5,2), (6,1), (7,0), (7,1), (6,2), (5,3), (4,4), (3,5),
        (2,6), (1,7), (2,7), (3,6), (4,5), (5,4), (6,3), (7,2),
        (7,3), (6,4), (5,5), (4,6), (3,7), (4,7), (5,6), (6,5),
        (7,4), (7,5), (6,6), (5,7), (6,7), (7,6), (7,7)
    ]
    
    positions = []
    for row, col in zigzag_indices:
        if is_embeddable(int(quant_block[row, col])):
            positions.append((row, col))
    return positions


# =============================================================================
# LSB EMBEDDING/EXTRACTION
# =============================================================================

def embed_bit_lsb(value: int, bit: int) -> int:
    """Embeds a bit into a coefficient using LSB modification."""
    if value > 0:
        return (value & ~1) | bit
    else:
        return -((abs(value) & ~1) | bit)


def extract_bit_lsb(value: int) -> int:
    """Extracts the LSB from a coefficient."""
    return abs(value) & 1


# =============================================================================
# FULL IMAGE OPERATIONS
# =============================================================================

def calculate_capacity(image: np.ndarray) -> int:
    """
    Calculates the maximum number of bits that can be embedded.
    Returns the count of embeddable coefficients.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    h, w = gray.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    
    total_capacity = 0
    for row in range(0, h8, 8):
        for col in range(0, w8, 8):
            block = gray[row:row+8, col:col+8]
            quant_block = encode_block(block)
            total_capacity += len(get_embeddable_positions(quant_block))
    
    return total_capacity


def embed_message(image: np.ndarray, message: str, use_ecc: bool = False) -> np.ndarray:
    """
    Embeds a message into an image using JSTEG algorithm.
    Works on the Y channel of YCrCb color space.
    
    Args:
        image: BGR image (numpy array)
        message: Text message to embed
        use_ecc: If True, uses error correction (3x repetition) for JPEG robustness
    
    Returns: Stego image (BGR format)
    """
    # Convert to YCrCb
    if len(image.shape) == 3:
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        Y, Cr, Cb = cv2.split(ycrcb)
    else:
        Y = image.copy()
        Cr, Cb = None, None
    
    h, w = Y.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    
    # Convert message to bits
    bits = text_to_bits(message)
    
    # Apply error correction if requested
    if use_ecc:
        bits = apply_repetition_encoding(bits)
    
    bit_index = 0
    total_bits = len(bits)
    
    # Check capacity
    capacity = calculate_capacity(image)
    if total_bits > capacity:
        ecc_note = " (with error correction)" if use_ecc else ""
        raise ValueError(f"Message too long{ecc_note}. Capacity: {capacity} bits, Required: {total_bits} bits")
    
    # Create output Y channel
    Y_stego = Y.copy()
    
    # Process each 8x8 block
    for row in range(0, h8, 8):
        for col in range(0, w8, 8):
            if bit_index >= total_bits:
                break
            
            block = Y[row:row+8, col:col+8]
            quant_block = encode_block(block)
            modified = False
            
            # Get embeddable positions and embed bits
            positions = get_embeddable_positions(quant_block)
            for r, c in positions:
                if bit_index >= total_bits:
                    break
                
                old_value = int(quant_block[r, c])
                new_value = embed_bit_lsb(old_value, bits[bit_index])
                
                if old_value != new_value:
                    quant_block[r, c] = new_value
                    modified = True
                
                bit_index += 1
            
            # Decode block back to spatial domain
            if modified:
                Y_stego[row:row+8, col:col+8] = decode_block(quant_block)
        
        if bit_index >= total_bits:
            break
    
    # Reconstruct color image
    if Cr is not None:
        ycrcb_stego = cv2.merge([Y_stego, Cr, Cb])
        return cv2.cvtColor(ycrcb_stego, cv2.COLOR_YCrCb2BGR)
    else:
        return Y_stego


def extract_message(stego_image: np.ndarray, use_ecc: bool = False) -> str:
    """
    Extracts a hidden message from a stego image.
    
    Args:
        stego_image: Stego image (BGR numpy array)
        use_ecc: If True, uses error correction (majority voting) for JPEG robustness
    
    Returns the extracted message string.
    """
    # Convert to Y channel
    if len(stego_image.shape) == 3:
        ycrcb = cv2.cvtColor(stego_image, cv2.COLOR_BGR2YCrCb)
        Y = cv2.split(ycrcb)[0]
    else:
        Y = stego_image
    
    h, w = Y.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    
    # Extract all bits
    extracted_bits = []
    message_length = None
    
    for row in range(0, h8, 8):
        for col in range(0, w8, 8):
            block = Y[row:row+8, col:col+8]
            quant_block = encode_block(block)
            
            positions = get_embeddable_positions(quant_block)
            for r, c in positions:
                bit = extract_bit_lsb(int(quant_block[r, c]))
                extracted_bits.append(bit)
                
                # For ECC mode, we need more bits before we can decode the length
                if use_ecc:
                    # Need 32 * REPETITION_COUNT bits for the length prefix
                    length_bits_needed = 32 * REPETITION_COUNT
                    if message_length is None and len(extracted_bits) >= length_bits_needed:
                        decoded_bits = apply_majority_voting(extracted_bits[:length_bits_needed])
                        message_length = 0
                        for i in range(32):
                            message_length = (message_length << 1) | decoded_bits[i]
                    
                    # Stop when we have enough encoded bits
                    if message_length is not None:
                        required_bits = (32 + message_length * 8) * REPETITION_COUNT
                        if len(extracted_bits) >= required_bits:
                            decoded_bits = apply_majority_voting(extracted_bits[:required_bits])
                            return bits_to_text(decoded_bits)
                else:
                    # Original non-ECC logic
                    if message_length is None and len(extracted_bits) == 32:
                        message_length = 0
                        for i in range(32):
                            message_length = (message_length << 1) | extracted_bits[i]
                    
                    # Stop when we have the full message
                    if message_length is not None:
                        required_bits = 32 + message_length * 8
                        if len(extracted_bits) >= required_bits:
                            return bits_to_text(extracted_bits)
    
    # Try to decode whatever we have
    if use_ecc:
        decoded_bits = apply_majority_voting(extracted_bits)
        return bits_to_text(decoded_bits)
    return bits_to_text(extracted_bits)
