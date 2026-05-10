import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import ImageTk, Image
import torch
import torchvision.transforms as transforms

from enhancement.enhancer import enhance_image
from utils.image_loader import load_image_pil

from skimage.metrics import peak_signal_noise_ratio, structural_similarity


class EnhanceTab(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Верхняя панель кнопок
        top = ttk.Frame(self)
        top.pack(fill="x", pady=10)

        ttk.Button(top, text="Загрузить", command=self.load).pack(side="left", padx=5)
        ttk.Button(top, text="Улучшить", command=self.enhance).pack(side="left", padx=5)
        ttk.Button(top, text="Сохранить", command=self.save).pack(side="left", padx=5)

        row = ttk.Frame(self)
        row.pack(fill="both", expand=True)

        self.canvas_orig = tk.Canvas(row, width=512, height=512, bg="gray")
        self.canvas_orig.pack(side="left", padx=10)

        self.canvas_proc = tk.Canvas(row, width=512, height=512, bg="gray")
        self.canvas_proc.pack(side="left", padx=10)

        self.original = None
        self.processed = None

        self.metrics = ttk.Label(
            self,
            text="PSNR: —\nSSIM: —",
            anchor="center",
            justify="center",
            wraplength=1050,
        )
        self.metrics.pack(fill="x", pady=(0, 10))

        def _sync_wrap(_event=None):
            w = self.winfo_width()
            if w > 1:
                self.metrics.configure(wraplength=max(120, w - 24))

        self.bind("<Configure>", _sync_wrap)
        self.after_idle(_sync_wrap)

    # ---------------------------------------------------------
    # ЗАГРУЗКА
    # ---------------------------------------------------------
    def load(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.png *.bmp")])
        if not path:
            return

        self.original = load_image_pil(path)
        self.processed = None

        self._show(self.original, self.canvas_orig)
        self.canvas_proc.delete("all")
        self.metrics.config(text="PSNR: —\nSSIM: —")

    # ---------------------------------------------------------
    # УЛУЧШЕНИЕ
    # ---------------------------------------------------------
    def enhance(self):
        if self.original is None:
            messagebox.showwarning("Ошибка", "Сначала загрузите изображение.")
            return

        # Улучшение
        self.processed = enhance_image(self.original)
        self._show(self.processed, self.canvas_proc)

        psnr, ssim = self._compute_psnr_ssim(self.original, self.processed)
        self.metrics.config(text=f"PSNR: {psnr:.2f}\nSSIM: {ssim:.3f}")

    @staticmethod
    def _compute_psnr_ssim(orig: Image.Image, proc: Image.Image) -> tuple[float, float]:
        """PSNR и SSIM между исходным и улучшенным кадром (одинаковая геометрия, [0, 1])."""
        w, h = orig.size
        if proc.size != (w, h):
            proc = proc.convert("RGB").resize((w, h), Image.BICUBIC)

        t = transforms.ToTensor()
        orig_np = t(orig.convert("RGB")).permute(1, 2, 0).numpy().astype(np.float64)
        proc_np = t(proc).permute(1, 2, 0).numpy().astype(np.float64)

        data_range = 1.0
        psnr = peak_signal_noise_ratio(orig_np, proc_np, data_range=data_range)
        try:
            ssim = structural_similarity(
                orig_np, proc_np, data_range=data_range, channel_axis=2
            )
        except TypeError:
            ssim = structural_similarity(
                orig_np, proc_np, data_range=data_range, multichannel=True
            )
        return float(psnr), float(ssim)

    # ---------------------------------------------------------
    # СОХРАНЕНИЕ
    # ---------------------------------------------------------
    def save(self):
        if self.processed is None:
            messagebox.showwarning("Ошибка", "Нет улучшенного изображения.")
            return

        path = filedialog.asksaveasfilename(defaultextension=".png")
        if path:
            self.processed.save(path)

    # ---------------------------------------------------------
    # ОТОБРАЖЕНИЕ
    # ---------------------------------------------------------
    def _show(self, img, canvas):
        canvas.delete("all")

        img_copy = img.copy()
        img_copy = img_copy.resize((512, 512), Image.BICUBIC)

        tk_img = ImageTk.PhotoImage(img_copy)

        if not hasattr(canvas, "images"):
            canvas.images = []
        canvas.images.append(tk_img)

        canvas.create_image(256, 256, image=tk_img)
