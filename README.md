# FrequencyStego: Frequency Domain Image Steganography

A capstone project implementing **JSTEG steganography algorithm** with optional **AES encryption**. This application hides secret messages inside JPEG images using Discrete Cosine Transform (DCT) coefficients.

---

## Table of Contents

1. [Introduction](#introduction)
2. [Theoretical Background](#theoretical-background)
   - [What is Steganography?](#what-is-steganography)
   - [JPEG Compression Pipeline](#jpeg-compression-pipeline)
   - [JSTEG Algorithm](#jsteg-algorithm)
3. [Implementation Details](#implementation-details)
   - [Project Structure](#project-structure)
   - [DCT Core Module](#dct-core-module)
   - [Embedding Process](#embedding-process)
   - [Extraction Process](#extraction-process)
   - [Encryption Layer](#encryption-layer)
4. [Technical Specifications](#technical-specifications)
5. [Usage](#usage)
6. [Limitations](#limitations)
7. [References](#references)

---

## Introduction

**Steganography** is the practice of hiding secret information within ordinary, non-secret data. Unlike cryptography which makes data unreadable, steganography conceals the very existence of the secret message.

This project implements **frequency domain steganography** using the **JSTEG algorithm**, which embeds data into the DCT coefficients of JPEG images. This approach offers improved robustness compared to spatial domain methods (like simple LSB substitution in pixel values).

### Key Features

- **JSTEG Algorithm**: Industry-standard frequency domain steganography
- **AES Encryption**: Optional password-based encryption using Fernet (AES-128-CBC)
- **Interactive Demo**: Streamlit-based web interface for embedding and extraction
- **Educational Visualization**: Step-by-step DCT pipeline demonstration

---

## Theoretical Background

### What is Steganography?

Steganography comes from Greek words meaning "covered writing." The goal is to hide information in a way that doesn't arouse suspicion. In digital image steganography:

- **Cover Image**: The original image used to hide data
- **Stego Image**: The image containing hidden data
- **Payload**: The secret message being hidden
- **Capacity**: Maximum amount of data that can be hidden

### JPEG Compression Pipeline

JPEG images use a lossy compression algorithm. Understanding this pipeline is crucial for JSTEG:

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   Original  │───▶│ Level Shift │───▶│     DCT     │───▶│ Quantization│
│   8×8 Block │    │   (-128)    │    │  Transform  │    │   (Lossy)   │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
     [0-255]          [-128,127]        Frequency         Integer
                                        Coefficients      Coefficients
```

#### Step 1: Level Shift
Pixel values are shifted from [0, 255] to [-128, 127] range. This centers the data around zero, which improves DCT efficiency.

```python
def level_shift(block):
    return np.float32(block) - 128
```

#### Step 2: Discrete Cosine Transform (DCT)
DCT converts spatial domain (pixels) to frequency domain (coefficients). An 8×8 block produces 64 coefficients:

- **DC Coefficient** (position [0,0]): Average brightness of the block
- **AC Coefficients** (all other positions): Frequency components

```
Low Frequency ──────────────────▶ High Frequency
┌────┬────┬────┬────┬────┬────┬────┬────┐
│ DC │ AC │ AC │ AC │ AC │ AC │ AC │ AC │
├────┼────┼────┼────┼────┼────┼────┼────┤
│ AC │ AC │ AC │ AC │ AC │ AC │ AC │ AC │
├────┼────┼────┼────┼────┼────┼────┼────┤
│    │    │    │    │    │    │    │    │
│    │    │  Low frequencies = smooth   │
│    │    │  High frequencies = edges   │
│    │    │                             │
└────┴────┴────┴────┴────┴────┴────┴────┘
```

#### Step 3: Quantization
DCT coefficients are divided by a quantization table and rounded. This is where JPEG loses information:

```python
QUANT_TABLE = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]
])

quantized = np.round(dct_block / QUANT_TABLE)
```

### JSTEG Algorithm

JSTEG (by Derek Upham, 1997) is one of the earliest and most widely known steganography techniques for JPEG images.

#### JSTEG Rules

1. **Skip DC coefficients**: Modifying DC changes the average brightness noticeably
2. **Skip zero coefficients**: Changing 0 to 1 creates statistical anomalies
3. **Skip ±1 coefficients**: These are also statistically sensitive
4. **Use LSB substitution**: Replace the least significant bit of suitable coefficients

#### Why Frequency Domain?

| Spatial Domain | Frequency Domain |
|----------------|------------------|
| Modifies pixel values directly | Modifies DCT coefficients |
| Vulnerable to image processing | More robust to compression |
| Easy to detect statistically | Harder to detect |
| Simple implementation | Requires understanding of DCT |

---

## Implementation Details

### Project Structure

```
FrequencyStego/
├── dct_core.py      # Core DCT operations (encode/decode blocks)
├── jsteg.py         # JSTEG embedding and extraction
├── crypto.py        # AES encryption/decryption
├── app.py           # Streamlit web interface
├── demo.py          # Educational DCT visualization
└── README.md        # This documentation
```

### DCT Core Module

`dct_core.py` contains the fundamental DCT operations:

```python
# Forward Pipeline (Encoding)
def level_shift(block)      # Subtract 128
def apply_dct(block)        # DCT transform
def quantize(dct_block)     # Divide by quant table

# Reverse Pipeline (Decoding)  
def dequantize(quant_block) # Multiply by quant table
def apply_idct(dct_block)   # Inverse DCT
def reverse_level_shift(block)  # Add 128

# Combined Operations
def encode_block(raw_block)   # Full encoding pipeline
def decode_block(quant_block) # Full decoding pipeline
```

### Embedding Process

The embedding process follows these steps:

#### Step 1: Message Preparation

```python
def text_to_bits(text: str) -> list[int]:
    """
    Converts text to bits with a 32-bit length prefix.
    Format: [32-bit length][UTF-8 message bits]
    """
    text_bytes = text.encode('utf-8')
    length = len(text_bytes)
    
    # 32-bit length prefix (allows messages up to 4GB)
    length_bits = [(length >> (31 - i)) & 1 for i in range(32)]
    
    # Message bits (8 bits per character for ASCII)
    message_bits = []
    for byte in text_bytes:
        for i in range(8):
            message_bits.append((byte >> (7 - i)) & 1)
    
    return length_bits + message_bits
```

**Example**: Message "Hi" becomes:
```
Length prefix (2 bytes): 00000000 00000000 00000000 00000010
Message bits:            01001000 (H=72)  01101001 (i=105)
Total: 32 + 16 = 48 bits
```

#### Step 2: Image Processing

The image is converted to YCrCb color space and only the Y (luminance) channel is modified:

```python
ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
Y, Cr, Cb = cv2.split(ycrcb)
```

**Why Y channel?** Human eyes are more sensitive to changes in color (Cr, Cb) than brightness (Y), so modifications to Y are less noticeable.

#### Step 3: Block Processing

The image is divided into 8×8 blocks, processed in raster scan order:

```python
for row in range(0, height, 8):
    for col in range(0, width, 8):
        block = Y[row:row+8, col:col+8]
        quant_block = encode_block(block)
        # ... embed bits ...
        Y_stego[row:row+8, col:col+8] = decode_block(quant_block)
```

#### Step 4: Coefficient Selection (Zigzag Order)

Coefficients are traversed in zigzag order, which follows the JPEG standard:

```
┌────┬────┬────┬────┬────┬────┬────┬────┐
│  0 │  1 │  5 │  6 │ 14 │ 15 │ 27 │ 28 │
├────┼────┼────┼────┼────┼────┼────┼────┤
│  2 │  4 │  7 │ 13 │ 16 │ 26 │ 29 │ 42 │
├────┼────┼────┼────┼────┼────┼────┼────┤
│  3 │  8 │ 12 │ 17 │ 25 │ 30 │ 41 │ 43 │
├────┼────┼────┼────┼────┼────┼────┼────┤
│  9 │ 11 │ 18 │ 24 │ 31 │ 40 │ 44 │ 53 │
├────┼────┼────┼────┼────┼────┼────┼────┤
│ 10 │ 19 │ 23 │ 32 │ 39 │ 45 │ 52 │ 54 │
├────┼────┼────┼────┼────┼────┼────┼────┤
│ 20 │ 22 │ 33 │ 38 │ 46 │ 51 │ 55 │ 60 │
├────┼────┼────┼────┼────┼────┼────┼────┤
│ 21 │ 34 │ 37 │ 47 │ 50 │ 56 │ 59 │ 61 │
├────┼────┼────┼────┼────┼────┼────┼────┤
│ 35 │ 36 │ 48 │ 49 │ 57 │ 58 │ 62 │ 63 │
└────┴────┴────┴────┴────┴────┴────┴────┘
```

Position 0 (DC) is always skipped. AC coefficients with values 0, 1, or -1 are also skipped.

```python
def is_embeddable(value: int) -> bool:
    return value not in (0, 1, -1)
```

#### Step 5: LSB Embedding

For each embeddable coefficient, the least significant bit is replaced:

```python
def embed_bit_lsb(value: int, bit: int) -> int:
    if value > 0:
        return (value & ~1) | bit  # Clear LSB, set to bit
    else:
        return -((abs(value) & ~1) | bit)
```

**Example**:
- Coefficient = 14 (binary: 1110), embed bit = 1 → Result = 15 (binary: 1111)
- Coefficient = 14 (binary: 1110), embed bit = 0 → Result = 14 (binary: 1110)
- Coefficient = -14, embed bit = 1 → Result = -15

#### Step 6: Block Reconstruction

After embedding, the block is decoded back to spatial domain:

```python
Y_stego[row:row+8, col:col+8] = decode_block(modified_quant_block)
```

### Extraction Process

Extraction is the reverse of embedding:

```python
def extract_message(stego_image: np.ndarray) -> str:
    # 1. Convert to Y channel
    Y = cv2.split(cv2.cvtColor(stego_image, cv2.COLOR_BGR2YCrCb))[0]
    
    # 2. Process blocks in same order as embedding
    extracted_bits = []
    for row in range(0, height, 8):
        for col in range(0, width, 8):
            block = Y[row:row+8, col:col+8]
            quant_block = encode_block(block)
            
            # 3. Extract LSB from each embeddable coefficient
            for r, c in get_embeddable_positions(quant_block):
                bit = abs(int(quant_block[r, c])) & 1
                extracted_bits.append(bit)
                
                # 4. Check if we have the complete message
                if len(extracted_bits) == 32:
                    # Read message length from first 32 bits
                    length = bits_to_int(extracted_bits[:32])
                
                if length and len(extracted_bits) >= 32 + length * 8:
                    return bits_to_text(extracted_bits)
    
    return bits_to_text(extracted_bits)
```

### Encryption Layer

The `crypto.py` module provides AES encryption using Fernet:

```python
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

def derive_key(password: str, salt: bytes = None) -> tuple[bytes, bytes]:
    """
    Derives a cryptographic key from password using PBKDF2.
    - 480,000 iterations (industry standard)
    - SHA-256 hash function
    - 16-byte random salt
    """
    if salt is None:
        salt = os.urandom(16)
    
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=480000,
    )
    key = base64.urlsafe_b64encode(kdf.derive(password.encode()))
    return key, salt
```

#### Encrypted Embedding Flow

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│  Plain   │───▶│   AES    │───▶│ Text to  │───▶│  JSTEG   │
│  Message │    │ Encrypt  │    │   Bits   │    │  Embed   │
└──────────┘    └──────────┘    └──────────┘    └──────────┘
                     │
              ┌──────┴──────┐
              │  Password   │
              │    + Salt   │
              └─────────────┘
```

#### Encrypted Extraction Flow

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│  Stego   │───▶│  JSTEG   │───▶│ Bits to  │───▶│   AES    │──▶ Message
│  Image   │    │ Extract  │    │   Text   │    │ Decrypt  │
└──────────┘    └──────────┘    └──────────┘    └──────────┘
                                                     │
                                              ┌──────┴──────┐
                                              │  Password   │
                                              └─────────────┘
```

---

## Technical Specifications

### Capacity Calculation

```
Capacity (bits) = Σ (embeddable coefficients per block)
                = Σ (coefficients where value ∉ {-1, 0, 1} and position ≠ (0,0))
```

For a typical 512×512 image:
- Total blocks: 64 × 64 = 4,096
- Average embeddable coefficients per block: ~5-10
- Estimated capacity: ~20,000 - 40,000 bits ≈ 2,500 - 5,000 characters

### Message Format

```
┌─────────────────────┬──────────────────────────────────────┐
│   Length Prefix     │           Message Payload            │
│     (32 bits)       │      (length × 8 bits)               │
└─────────────────────┴──────────────────────────────────────┘
```

### Encryption Overhead

Fernet encryption adds approximately:
- 16 bytes salt
- 16 bytes IV
- 16 bytes HMAC
- Padding (up to 16 bytes)

**Total overhead**: ~150-200 bytes

---

## Usage

### Installation

```bash
# Clone the repository
cd FrequencyStego

# Install dependencies using Poetry
poetry install

# Or using pip
pip install streamlit opencv-python numpy pillow cryptography
```

### Running the Application

```bash
# Main application
poetry run streamlit run app.py

# Educational demo (single bit embedding visualization)
poetry run streamlit run demo.py
```

### Programmatic Usage

```python
from jsteg import embed_message, extract_message
from crypto import encrypt_message, decrypt_message
import cv2

# Load image
image = cv2.imread("cover.jpg")

# Simple embedding
stego = embed_message(image, "Hello, World!")
cv2.imwrite("stego.jpg", stego)

# Extraction
stego = cv2.imread("stego.jpg")
message = extract_message(stego)
print(message)  # "Hello, World!"

# With encryption
encrypted = encrypt_message("Secret!", "mypassword")
stego = embed_message(image, encrypted)

# Decryption
extracted = extract_message(stego)
decrypted = decrypt_message(extracted, "mypassword")
```

---

## Limitations

1. **JPEG Recompression**: If the stego image is saved as JPEG and reloaded, the hidden data will be corrupted due to lossy compression.

2. **Image Modifications**: Any image processing (resize, crop, filter) will destroy the hidden message.

3. **Statistical Detection**: JSTEG is vulnerable to chi-square statistical analysis, which can detect the presence of hidden data.

4. **Capacity Constraints**: Large messages or small images may not have enough embeddable coefficients.

---

## References

1. Upham, D. (1997). "JSTEG". Available at: https://zooid.org/~paul/crypto/jsteg/

2. Westfeld, A., & Pfitzmann, A. (1999). "Attacks on Steganographic Systems". Information Hiding, LNCS 1768.

3. Wallace, G. K. (1991). "The JPEG Still Picture Compression Standard". Communications of the ACM.

4. NIST (2023). "Recommendation for Password-Based Key Derivation". NIST SP 800-132.

---

## License

This project is developed for educational purposes as part of a capstone project. It is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Authors

* **Emre Tuncer**
