"""
JSTEG Steganography Application
===============================
Streamlit interface for embedding and extracting hidden messages in images.
"""

import streamlit as st
import cv2
import numpy as np
from io import BytesIO
from PIL import Image

from jsteg import embed_message, extract_message, calculate_capacity, text_to_bits, REPETITION_COUNT
from crypto import encrypt_message, decrypt_message
from cryptography.fernet import InvalidToken


st.set_page_config(
    page_title="JSTEG Steganography",
    page_icon="🔐",
    layout="wide"
)

st.title("🔐 JSTEG Steganography")
st.markdown("Hide secret messages inside images using frequency domain steganography")


def load_image(uploaded_file) -> np.ndarray:
    """Loads an uploaded image as BGR numpy array."""
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


def image_to_bytes(image: np.ndarray, quality: int = 100) -> bytes:
    """Converts BGR image to JPEG bytes for download using cv2 for better DCT preservation."""
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    _, buffer = cv2.imencode('.jpg', image, encode_params)
    return buffer.tobytes()


# =============================================================================
# TABS
# =============================================================================

tab1, tab2, tab3 = st.tabs(["📥 Embed Message", "📤 Extract Message", "🔒 Encrypted Mode"])


# =============================================================================
# TAB 1: EMBED MESSAGE
# =============================================================================

with tab1:
    st.header("Embed a Secret Message")
    
    col1, col2 = st.columns(2)
    
    with col1:
        uploaded = st.file_uploader("Upload Cover Image", type=["jpg", "jpeg"], key="embed_upload")
        
        if uploaded:
            image = load_image(uploaded)
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Cover Image", width="stretch")
            
            # Calculate capacity
            capacity = calculate_capacity(image)
            max_chars = (capacity - 32) // 8  # 32 bits for length prefix
            st.info(f"📊 Capacity: **{capacity:,}** bits (~**{max_chars:,}** characters)")
    
    with col2:
        message = st.text_area("Secret Message", height=150, placeholder="Type your secret message here...")
        
        if uploaded and message:
            required_bits = len(text_to_bits(message))
            st.caption(f"Message requires {required_bits:,} bits")
            
            if required_bits > capacity:
                st.error(f"❌ Message too long! Reduce by {required_bits - capacity} bits.")
            else:
                if st.button("🔐 Embed Message", type="primary", use_container_width=True):
                    with st.spinner("Embedding message..."):
                        try:
                            stego_image = embed_message(image, message)
                            st.success("✅ Message embedded successfully!")
                            
                            # Show result
                            st.image(cv2.cvtColor(stego_image, cv2.COLOR_BGR2RGB), 
                                    caption="Stego Image", width="stretch")
                            
                            # Download button
                            img_bytes = image_to_bytes(stego_image)
                            st.download_button(
                                "⬇️ Download Stego Image",
                                data=img_bytes,
                                file_name="stego_image.jpg",
                                mime="image/jpeg",
                                use_container_width=True
                            )
                        except Exception as e:
                            st.error(f"Error: {e}")


# =============================================================================
# TAB 2: EXTRACT MESSAGE
# =============================================================================

with tab2:
    st.header("Extract Hidden Message")
    
    uploaded_stego = st.file_uploader("Upload Stego Image", type=["jpg", "jpeg"], key="extract_upload")
    
    if uploaded_stego:
        col1, col2 = st.columns(2)
        
        with col1:
            stego_image = load_image(uploaded_stego)
            st.image(cv2.cvtColor(stego_image, cv2.COLOR_BGR2RGB), caption="Stego Image", width="stretch")
        
        with col2:
            if st.button("🔓 Extract Message", type="primary", use_container_width=True):
                with st.spinner("Extracting message..."):
                    try:
                        extracted = extract_message(stego_image)
                        st.success("✅ Message extracted successfully!")
                        st.text_area("Extracted Message", value=extracted, height=150, disabled=True)
                    except Exception as e:
                        st.error(f"Error: {e}")


# =============================================================================
# TAB 3: ENCRYPTED MODE
# =============================================================================

with tab3:
    st.header("Encrypted Steganography")
    st.markdown("Messages are encrypted with AES before embedding")
    
    mode = st.radio("Operation", ["Embed Encrypted", "Extract Encrypted"], horizontal=True)
    
    if mode == "Embed Encrypted":
        col1, col2 = st.columns(2)
        
        with col1:
            enc_uploaded = st.file_uploader("Upload Cover Image", type=["jpg", "jpeg"], key="enc_embed_upload")
            
            if enc_uploaded:
                enc_image = load_image(enc_uploaded)
                st.image(cv2.cvtColor(enc_image, cv2.COLOR_BGR2RGB), caption="Cover Image", width="stretch")
                
                capacity = calculate_capacity(enc_image)
                # ECC uses 3x more bits, so effective capacity is reduced
                effective_capacity = capacity // REPETITION_COUNT
                st.info(f"📊 Capacity: **{effective_capacity:,}** bits (with error correction)")
        
        with col2:
            enc_message = st.text_area("Secret Message", height=100, key="enc_message", 
                                       placeholder="Type your secret message...")
            password = st.text_input("Password", type="password", key="enc_password")
            password_confirm = st.text_input("Confirm Password", type="password", key="enc_password_confirm")
            
            if enc_uploaded and enc_message and password:
                if password != password_confirm:
                    st.warning("⚠️ Passwords do not match")
                else:
                    if st.button("🔐 Encrypt & Embed", type="primary", use_container_width=True):
                        with st.spinner("Encrypting and embedding..."):
                            try:
                                # Encrypt message first
                                encrypted = encrypt_message(enc_message, password)
                                
                                # Check capacity (with ECC overhead)
                                required = len(text_to_bits(encrypted)) * REPETITION_COUNT
                                if required > capacity:
                                    st.error(f"❌ Encrypted message too long ({required} bits > {capacity} bits)")
                                else:
                                    stego = embed_message(enc_image, encrypted, use_ecc=True)
                                    st.success("✅ Encrypted message embedded with error correction!")
                                    
                                    st.image(cv2.cvtColor(stego, cv2.COLOR_BGR2RGB), 
                                            caption="Stego Image", width="stretch")
                                    
                                    img_bytes = image_to_bytes(stego)
                                    st.download_button(
                                        "⬇️ Download Stego Image",
                                        data=img_bytes,
                                        file_name="encrypted_stego.jpg",
                                        mime="image/jpeg",
                                        use_container_width=True
                                    )
                            except Exception as e:
                                st.error(f"Error: {e}")
    
    else:  # Extract Encrypted
        col1, col2 = st.columns(2)
        
        with col1:
            dec_uploaded = st.file_uploader("Upload Stego Image", type=["jpg", "jpeg"], key="dec_upload")
            
            if dec_uploaded:
                dec_image = load_image(dec_uploaded)
                st.image(cv2.cvtColor(dec_image, cv2.COLOR_BGR2RGB), caption="Stego Image", width="stretch")
        
        with col2:
            dec_password = st.text_input("Password", type="password", key="dec_password")
            
            if dec_uploaded and dec_password:
                if st.button("🔓 Extract & Decrypt", type="primary", use_container_width=True):
                    with st.spinner("Extracting and decrypting..."):
                        try:
                            # Extract encrypted message with error correction
                            encrypted = extract_message(dec_image, use_ecc=True)
                            
                            # Decrypt with password
                            decrypted = decrypt_message(encrypted, dec_password)
                            st.success("✅ Message decrypted successfully!")
                            st.text_area("Decrypted Message", value=decrypted, height=150, disabled=True)
                        
                        except InvalidToken:
                            st.error("❌ Wrong password or corrupted data")
                        except Exception as e:
                            st.error(f"Error: {e}")


# =============================================================================
# SIDEBAR INFO
# =============================================================================

with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    **JSTEG Algorithm**
    
    This application uses the JSTEG steganography technique:
    
    1. Image is split into 8×8 blocks
    2. Each block undergoes DCT transform
    3. Message bits replace LSB of AC coefficients
    4. Modified blocks are reconstructed
    
    **Tips:**
    - Larger images can hold more data
    - Encrypted mode adds ~150 bytes overhead
    """)
