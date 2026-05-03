from pathlib import Path

import numpy as np
import torch
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_WEIGHTS_PATH = Path(__file__).resolve().parent / "waternet_weights.pt"

# архитектура и пре/постпроцесс из tnwei/waternet; веса — из папки проекта при наличии файла
if _WEIGHTS_PATH.is_file():
    preprocess, postprocess, model = torch.hub.load(
        "tnwei/waternet",
        "waternet",
        pretrained=False,
        device=device,
    )
    state = torch.load(_WEIGHTS_PATH, map_location=device)
    model.load_state_dict(state)
else:
    preprocess, postprocess, model = torch.hub.load(
        "tnwei/waternet",
        "waternet",
        pretrained=True,
        device=device,
    )
model.eval()


def enhance_image(pil_img: Image.Image) -> Image.Image:
    # PIL -> RGB numpy (H, W, 3)
    rgb_arr = np.array(pil_img.convert("RGB"))

    # официальный препроцесс: делает wb, gc, he, 12 каналов и т.д.
    rgb_ten, wb_ten, he_ten, gc_ten = preprocess(rgb_arr)

    rgb_ten = rgb_ten.to(device)
    wb_ten = wb_ten.to(device)
    he_ten = he_ten.to(device)
    gc_ten = gc_ten.to(device)

    with torch.no_grad():
        out_ten = model(rgb_ten, wb_ten, he_ten, gc_ten)

    # обратно в numpy (H, W, 3, uint8)
    out_arr = postprocess(out_ten)[0]
    out_pil = Image.fromarray(out_arr)

    # если нужно сохранить исходный размер — можно просто вернуть как есть,
    # либо при желании ресайзнуть под original_size
    return out_pil
