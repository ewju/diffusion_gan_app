from PIL import Image


def load_image_pil(path: str):
    try:
        img = Image.open(path).convert("RGB")
        return img
    except:
        return None
