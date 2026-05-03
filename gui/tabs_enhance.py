import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import ImageTk, Image
import torch
import torchvision.transforms as transforms

from enhancement.enhancer import enhance_image
from utils.image_loader import load_image_pil

# Метрики из skimage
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

        # Канвасы
        self.canvas_orig = tk.Canvas(self, width=512, height=512, bg="gray")
        self.canvas_orig.pack(side="left", padx=10)

        self.canvas_proc = tk.Canvas(self, width=512, height=512, bg="gray")
        self.canvas_proc.pack(side="left", padx=10)

        # Хранение изображений
        self.original = None
        self.processed = None

        # Метрики
        self.metrics = ttk.Label(self, text="PSNR: -, SSIM: -")
        self.metrics.pack(pady=10)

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
        self.metrics.config(text="PSNR: -, SSIM: -")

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

        # Метрики
        orig_np = transforms.ToTensor()(self.original).permute(1, 2, 0).numpy()
        proc_np = transforms.ToTensor()(self.processed).permute(1, 2, 0).numpy()

        psnr = peak_signal_noise_ratio(orig_np, proc_np, data_range=1.0)
        ssim = structural_similarity(orig_np, proc_np, channel_axis=2)

        self.metrics.config(text=f"PSNR: {psnr:.2f} | SSIM: {ssim:.3f}")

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
