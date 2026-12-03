"""供网页上传和桌面预览共用的图片方向和颜色处理。"""

from PIL import Image, ImageOps


def oriented_rgb(image: Image.Image) -> Image.Image:
    """按 EXIF 转正图片，并在白底上合成透明区域。"""
    ImageOps.exif_transpose(image, in_place=True)
    if not image.has_transparency_data:
        return image.convert("RGB")

    rgba = image.convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    return rgb
