import os
import tkinter as tk
from pathlib import Path
from tkinter import ttk, messagebox
from PIL import ImageTk, Image
import torch
import torchvision.transforms as transforms
import threading

from model.diffusion_gan import load_trained_model
from model.notebook_diffusion import load_notebook_checkpoint
from model.categories import CATEGORIES, CATEGORY_TO_ID

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = _PROJECT_ROOT / "checkpoints" / "checkpoint_best.pt"
_DEFAULT_NOTEBOOK_CKPT = _PROJECT_ROOT / "checkpoints" / "diffusion_gan.pt"
_NOTEBOOK_CKPT = Path(
    os.environ.get("UNDERWATER_DIFFUSION_CKPT", str(_DEFAULT_NOTEBOOK_CKPT))
)


class GenerateTab(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = None
        self._category_to_id: dict[str, int] = {}
        categories: list[str] = list(CATEGORIES)

        try:
            if _NOTEBOOK_CKPT.is_file():
                self.model, categories = load_notebook_checkpoint(_NOTEBOOK_CKPT, self.device)
                self._category_to_id = {n: i for i, n in enumerate(categories)}
            elif DEFAULT_CHECKPOINT.is_file():
                self.model = load_trained_model(
                    str(DEFAULT_CHECKPOINT),
                    device=self.device,
                )
                self._category_to_id = dict(CATEGORY_TO_ID)
                categories = list(CATEGORIES)
            else:
                raise FileNotFoundError(
                    f"Нет чекпоинта: ни {_NOTEBOOK_CKPT}, ни {DEFAULT_CHECKPOINT}"
                )
        except Exception as e:
            messagebox.showerror(
                "Ошибка загрузки модели",
                f"Не удалось загрузить модель:\n{e}",
            )
            self.model = None
            self._category_to_id = dict(CATEGORY_TO_ID)
            categories = list(CATEGORIES)

        # Заголовок
        ttk.Label(
            self,
            text="Генерация подводных изображений (Diffusion-GAN)",
            font=("Segoe UI", 14),
        ).pack(pady=10)

        # Параметры
        params = ttk.LabelFrame(self, text="Параметры генерации")
        params.pack(fill="x", padx=10, pady=10)

        ttk.Label(params, text="Категория:").grid(row=0, column=0, padx=5, pady=5)

        self.style_var = tk.StringVar(value=categories[0] if categories else "")
        self._category_combo = ttk.Combobox(
            params,
            textvariable=self.style_var,
            values=categories,
            state="readonly" if categories else "disabled",
        )
        self._category_combo.grid(row=0, column=1)

        ttk.Button(
            self,
            text="Сгенерировать",
            command=lambda: threading.Thread(target=self.generate).start(),
        ).pack(pady=10)

        # Канвас для изображения
        self.canvas = tk.Canvas(self, width=512, height=512, bg="black")
        self.canvas.pack(pady=10)

        # Метрики (пусто, т.к. для генерации не нужны)
        self.metrics = ttk.Label(self, text="")
        self.metrics.pack()

        self.tk_image = None

    # ---------------------------------------------------------
    # ГЕНЕРАЦИЯ
    # ---------------------------------------------------------
    def generate(self):
        if self.model is None:
            messagebox.showerror("Ошибка", "Модель не загружена.")
            return

        try:
            style = self.style_var.get()
            class_id = self._category_to_id[style]

            with torch.no_grad():
                x = self.model.generate_image(class_id=class_id, device=self.device)

            x = x.squeeze(0).clamp(-1, 1)
            x = x * 0.5 + 0.5

            img = transforms.ToPILImage()(x.cpu())
            img = img.resize((512, 512), Image.BICUBIC)

            self.tk_image = ImageTk.PhotoImage(img)
            self.canvas.delete("all")
            self.canvas.create_image(256, 256, image=self.tk_image)

            self.metrics.config(text="")

        except Exception as e:
            messagebox.showerror("Ошибка генерации", str(e))
