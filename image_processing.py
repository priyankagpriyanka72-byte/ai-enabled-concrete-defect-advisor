"""
AI-ENABLED CONCRETE DEFECT DETECTION, PREVENTION AND REPAIR ADVISORY APP
Backwards-compatible facade for image_preprocessing.py.
"""

from image_preprocessing import (
    ALLOWED_EXTENSIONS,
    allowed_file,
    pil_to_bgr,
    validate_image_file,
    decode_base64_image,
    load_image_from_path,
    verify_concrete_suitability,
    extract_concrete_features,
    generate_inspection_overlay,
)

__all__ = [
    "ALLOWED_EXTENSIONS",
    "allowed_file",
    "pil_to_bgr",
    "validate_image_file",
    "decode_base64_image",
    "load_image_from_path",
    "verify_concrete_suitability",
    "extract_concrete_features",
    "generate_inspection_overlay",
]
