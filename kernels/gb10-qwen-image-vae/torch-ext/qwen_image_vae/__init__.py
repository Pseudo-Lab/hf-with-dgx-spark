from diffusers import AutoencoderKLQwenImage

from . import _image
from ._adapter import _DEFAULTS, VAEAdapter, kernelize_vae, unkernelize_vae
from ._image import decode_image, encode_image

_DEFAULTS[AutoencoderKLQwenImage] = (_image, _image.QwenImageAdapter)

__all__ = ["VAEAdapter", "decode_image", "encode_image", "kernelize_vae", "unkernelize_vae"]
