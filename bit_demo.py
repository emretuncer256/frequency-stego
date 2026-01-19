"""
Frequency Domain Steganography Demo
====================================
This application demonstrates the JPEG compression pipeline and bit embedding.
"""

import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Import our core module
from dct_core import (
    QUANT_TABLE,
    level_shift, apply_dct, quantize,
    dequantize, apply_idct, reverse_level_shift,
    encode_block, decode_block,
    embed_bit, extract_bit
)

# --- PAGE CONFIGURATION ---
st.set_page_config(layout="wide", page_title="Steganography Demo")
st.title("🔬 Frequency Domain Steganography Demo")

# --- SIDEBAR ---
st.sidebar.header("⚙️ Settings")
uploaded_file = st.sidebar.file_uploader("Upload Image", type=['jpg', 'png', 'jpeg'])
if uploaded_file:
    st.sidebar.image(uploaded_file, "Input Image")

if uploaded_file is not None:
    # Load image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, 1)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_ycbcr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = cv2.split(img_ycbcr)
    h, w = Y.shape
    
    # Block selection
    st.sidebar.markdown("---")
    st.sidebar.subheader("📍 8x8 Block Selection")
    max_x, max_y = max(0, w - 8), max(0, h - 8)
    col_select = st.sidebar.slider("X (Column)", 0, max_x, max_x // 2)
    row_select = st.sidebar.slider("Y (Row)", 0, max_y, max_y // 2)
    
    # Extract 8x8 block
    raw_block = Y[row_select:row_select+8, col_select:col_select+8]
    
    # =========================================================================
    # SECTION 1: FULL PIPELINE DEMONSTRATION
    # =========================================================================
    st.header("📊 Section 1: JPEG Pipeline - Forward & Backward")
    st.markdown("How is the image reconstructed after quantization?")
    
    # FORWARD PIPELINE
    st.subheader("➡️ Forward Pipeline (Encoding)")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Step 1: Original
    with col1:
        st.markdown("**1. Original Block**")
        st.caption("Raw pixel values (0-255)")
        fig1, ax1 = plt.subplots(figsize=(4, 4))
        ax1.imshow(raw_block, cmap='gray', vmin=0, vmax=255)
        for i in range(8):
            for j in range(8):
                ax1.text(j, i, int(raw_block[i, j]), ha="center", va="center", 
                        color="red", fontsize=8)
        ax1.set_title("Original")
        ax1.axis('off')
        st.pyplot(fig1)
        plt.close()
    
    # Step 2: Level Shift
    shifted_block = level_shift(raw_block)
    with col2:
        st.markdown("**2. Level Shift (-128)**")
        st.caption("Zero-centered values")
        fig2, ax2 = plt.subplots(figsize=(4, 4))
        ax2.imshow(shifted_block, cmap='RdBu', vmin=-128, vmax=127)
        for i in range(8):
            for j in range(8):
                ax2.text(j, i, int(shifted_block[i, j]), ha="center", va="center", 
                        color="black", fontsize=8)
        ax2.set_title("Shifted")
        ax2.axis('off')
        st.pyplot(fig2)
        plt.close()
    
    # Step 3: DCT
    dct_block = apply_dct(shifted_block)
    with col3:
        st.markdown("**3. DCT**")
        st.caption("Frequency coefficients")
        fig3, ax3 = plt.subplots(figsize=(4, 4))
        dct_vis = np.log(np.abs(dct_block) + 1)
        ax3.imshow(dct_vis, cmap='viridis')
        for i in range(8):
            for j in range(8):
                val = int(dct_block[i, j])
                ax3.text(j, i, val, ha="center", va="center", 
                        color="white" if abs(val) < 50 else "black", fontsize=7)
        ax3.set_title("DCT")
        ax3.axis('off')
        st.pyplot(fig3)
        plt.close()
    
    # Step 4: Quantization
    quant_block = quantize(dct_block)
    with col4:
        st.markdown("**4. Quantization**")
        st.caption("Compressed coefficients")
        fig4, ax4 = plt.subplots(figsize=(4, 4))
        ax4.imshow(quant_block, cmap='magma')
        for i in range(8):
            for j in range(8):
                val = int(quant_block[i, j])
                color = "gray" if val == 0 else "white"
                ax4.text(j, i, val, ha="center", va="center", color=color, fontsize=8)
        ax4.set_title("Quantized")
        ax4.axis('off')
        st.pyplot(fig4)
        plt.close()
    
    st.markdown("---")
    
    # BACKWARD PIPELINE
    st.subheader("⬅️ Backward Pipeline (Decoding)")
    
    col5, col6, col7, col8 = st.columns(4)
    
    # Step 5: Dequantization
    dequant_block = dequantize(quant_block)
    with col5:
        st.markdown("**5. Dequantization**")
        st.caption("Multiply by quantization table")
        fig5, ax5 = plt.subplots(figsize=(4, 4))
        dequant_vis = np.log(np.abs(dequant_block) + 1)
        ax5.imshow(dequant_vis, cmap='viridis')
        for i in range(8):
            for j in range(8):
                val = int(dequant_block[i, j])
                ax5.text(j, i, val, ha="center", va="center", 
                        color="white" if abs(val) < 50 else "black", fontsize=7)
        ax5.set_title("Dequantized")
        ax5.axis('off')
        st.pyplot(fig5)
        plt.close()
    
    # Step 6: IDCT
    idct_block = apply_idct(dequant_block)
    with col6:
        st.markdown("**6. Inverse DCT**")
        st.caption("Frequency -> Spatial")
        fig6, ax6 = plt.subplots(figsize=(4, 4))
        ax6.imshow(idct_block, cmap='RdBu', vmin=-128, vmax=127)
        for i in range(8):
            for j in range(8):
                ax6.text(j, i, int(idct_block[i, j]), ha="center", va="center", 
                        color="black", fontsize=8)
        ax6.set_title("IDCT")
        ax6.axis('off')
        st.pyplot(fig6)
        plt.close()
    
    # Step 7: Reverse Level Shift
    reconstructed = reverse_level_shift(idct_block)
    with col7:
        st.markdown("**7. +128 Shift**")
        st.caption("Reconstructed pixel values")
        fig7, ax7 = plt.subplots(figsize=(4, 4))
        ax7.imshow(reconstructed, cmap='gray', vmin=0, vmax=255)
        for i in range(8):
            for j in range(8):
                ax7.text(j, i, int(reconstructed[i, j]), ha="center", va="center", 
                        color="red", fontsize=8)
        ax7.set_title("Reconstructed")
        ax7.axis('off')
        st.pyplot(fig7)
        plt.close()
    
    # Step 8: Comparison
    with col8:
        st.markdown("**8. Comparison**")
        diff = np.abs(raw_block.astype(np.float32) - reconstructed.astype(np.float32))
        mse = np.mean(diff ** 2)
        st.caption(f"MSE: {mse:.2f}")
        fig8, ax8 = plt.subplots(figsize=(4, 4))
        ax8.imshow(diff, cmap='hot', vmin=0, vmax=20)
        for i in range(8):
            for j in range(8):
                ax8.text(j, i, int(diff[i, j]), ha="center", va="center", 
                        color="white", fontsize=8)
        ax8.set_title("Difference |Orig - Recon|")
        ax8.axis('off')
        st.pyplot(fig8)
        plt.close()
    
    st.success(f"""
    **Result:** There is loss due to quantization. Mean Squared Error (MSE): **{mse:.2f}**
    
    Non-zero values show pixel differences between original and reconstructed.
    """)
    
    # =========================================================================
    # SECTION 2: BIT EMBEDDING DEMO
    # =========================================================================
    st.markdown("---")
    st.header("🔐 Section 2: Bit Embedding Demo (LSB Steganography)")
    st.markdown("Can we embed a bit in a DCT coefficient and read it back?")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("🎯 Bit Embedding Settings")
    
    # Coefficient selection
    target_row = st.sidebar.selectbox("Row (0-7)", range(8), index=1)
    target_col = st.sidebar.selectbox("Column (0-7)", range(8), index=1)
    bit_to_embed = st.sidebar.radio("Bit to Embed", [0, 1], horizontal=True)
    
    # Target coefficient info
    original_coef = int(quant_block[target_row, target_col])
    
    col_demo1, col_demo2, col_demo3 = st.columns(3)
    
    with col_demo1:
        st.subheader("📥 Original State")
        st.metric("Selected Coefficient", f"[{target_row}, {target_col}]")
        st.metric("Value", original_coef)
        st.metric("Current LSB", abs(original_coef) % 2)
        
        if original_coef == 0:
            st.warning("⚠️ This coefficient is 0. JSteg algorithm skips zero values!")
    
    with col_demo2:
        st.subheader("✏️ Bit Embedding")
        
        # Embed bit
        modified_block = embed_bit(quant_block, target_row, target_col, bit_to_embed)
        new_coef = int(modified_block[target_row, target_col])
        
        st.metric("Bit to Embed", bit_to_embed)
        st.metric("New Value", new_coef, delta=new_coef - original_coef)
        st.metric("New LSB", abs(new_coef) % 2)
        
        if original_coef != 0:
            st.info(f"Change: {original_coef} → {new_coef}")
    
    with col_demo3:
        st.subheader("📤 Bit Extraction")
        
        # Extract bit
        extracted_bit = extract_bit(modified_block, target_row, target_col)
        
        st.metric("Extracted Bit", extracted_bit)
        
        if extracted_bit == bit_to_embed:
            st.success("✅ Success! Embedded bit was read correctly.")
        else:
            st.error("❌ Error! Bit mismatch.")
    
    # Visual comparison
    st.markdown("### 📊 Block Comparison")
    
    col_vis1, col_vis2, col_vis3 = st.columns(3)
    
    with col_vis1:
        st.markdown("**Original Quantized Block**")
        fig_q1, ax_q1 = plt.subplots(figsize=(4, 4))
        ax_q1.imshow(quant_block, cmap='magma')
        for i in range(8):
            for j in range(8):
                val = int(quant_block[i, j])
                color = "cyan" if (i == target_row and j == target_col) else ("gray" if val == 0 else "white")
                weight = "bold" if (i == target_row and j == target_col) else "normal"
                ax_q1.text(j, i, val, ha="center", va="center", color=color, fontweight=weight, fontsize=9)
        ax_q1.set_title("Before Embedding")
        ax_q1.axis('off')
        st.pyplot(fig_q1)
        plt.close()
    
    with col_vis2:
        st.markdown("**Modified Quantized Block**")
        fig_q2, ax_q2 = plt.subplots(figsize=(4, 4))
        ax_q2.imshow(modified_block, cmap='magma')
        for i in range(8):
            for j in range(8):
                val = int(modified_block[i, j])
                color = "lime" if (i == target_row and j == target_col) else ("gray" if val == 0 else "white")
                weight = "bold" if (i == target_row and j == target_col) else "normal"
                ax_q2.text(j, i, val, ha="center", va="center", color=color, fontweight=weight, fontsize=9)
        ax_q2.set_title("After Embedding")
        ax_q2.axis('off')
        st.pyplot(fig_q2)
        plt.close()
    
    with col_vis3:
        st.markdown("**Reconstructed Image Difference**")
        # Decode both blocks
        recon_original = decode_block(quant_block)
        recon_modified = decode_block(modified_block)
        diff_recon = np.abs(recon_original.astype(np.float32) - recon_modified.astype(np.float32))
        
        fig_diff, ax_diff = plt.subplots(figsize=(4, 4))
        ax_diff.imshow(diff_recon, cmap='hot', vmin=0, vmax=5)
        for i in range(8):
            for j in range(8):
                ax_diff.text(j, i, int(diff_recon[i, j]), ha="center", va="center", 
                            color="white", fontsize=9)
        ax_diff.set_title("Reconstruction Diff")
        ax_diff.axis('off')
        st.pyplot(fig_diff)
        plt.close()
    
    st.info(f"""
    **Summary:** 
    - Coefficient at [{target_row}, {target_col}]: **{original_coef}** → **{new_coef}**
    - Bit **{bit_to_embed}** embedded using LSB modification
    - Extraction result: **{extracted_bit}** {"✓" if extracted_bit == bit_to_embed else "✗"}
    - Maximum pixel difference in reconstructed image: **{int(np.max(diff_recon))}**
    """)

else:
    st.info("👈 Please upload an image from the sidebar.")
    
    # Explanation
    st.markdown("""
    ## What Does This Demo Show?
    
    ### 📊 Section 1: JPEG Pipeline
    Core steps of JPEG compression and **reconstruction** process:
    1. **Forward:** Original → Level Shift → DCT → Quantization
    2. **Backward:** Quantization → Dequantization → IDCT → Reconstructed
    
    ### 🔐 Section 2: Bit Embedding
    Using **LSB (Least Significant Bit)** technique on a coefficient in 8x8 block:
    1. Embed a bit (0 or 1)
    2. Read the embedded bit back
    3. Show visual effect of the change
    """)
