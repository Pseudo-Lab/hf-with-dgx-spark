from diffusers import AutoencoderKLQwenImage

from . import _qwen_image
from ._adapter import _DEFAULTS, KLAdapter, VAEAdapter, kernelize_vae, unkernelize_vae
from ._forwards import upsample_2x_forward
from ._qwen_image import decode_image, encode_image

_DEFAULTS[AutoencoderKLQwenImage] = (_qwen_image, _qwen_image.QwenImageAdapter)

__all__ = [
    "KLAdapter",
    "VAEAdapter",
    "decode_image",
    "encode_image",
    "kernelize_vae",
    "unkernelize_vae",
    "upsample_2x_forward",
]
