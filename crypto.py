"""
Crypto Module
=============
Provides encryption and decryption for steganography messages using Fernet (AES-128-CBC).
"""

import base64
import os
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC


def derive_key(password: str, salt: bytes = None) -> tuple[bytes, bytes]:
    """
    Derives a Fernet-compatible key from a password using PBKDF2.
    Returns: (key, salt)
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


def encrypt_message(message: str, password: str) -> str:
    """
    Encrypts a message with a password.
    Returns: Base64 encoded string containing salt + encrypted data.
    """
    key, salt = derive_key(password)
    f = Fernet(key)
    encrypted = f.encrypt(message.encode())
    
    # Combine salt and encrypted data
    combined = salt + encrypted
    return base64.urlsafe_b64encode(combined).decode()


def decrypt_message(encrypted: str, password: str) -> str:
    """
    Decrypts an encrypted message with a password.
    Raises InvalidToken if password is incorrect.
    """
    combined = base64.urlsafe_b64decode(encrypted.encode())
    salt = combined[:16]
    encrypted_data = combined[16:]
    
    key, _ = derive_key(password, salt)
    f = Fernet(key)
    
    decrypted = f.decrypt(encrypted_data)
    return decrypted.decode()
