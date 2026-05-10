import tkinter as tk
from tkinter import ttk

from gui.tabs_generate import GenerateTab
from gui.tabs_enhance import EnhanceTab
from gui.tabs_train import TrainTab


def run_app():
    root = tk.Tk()
    root.title("Underwater Diffusion-GAN")
    root.geometry("1200x1100")

    notebook = ttk.Notebook(root)
    notebook.pack(expand=True, fill="both")

    tab_generate = GenerateTab(notebook)
    tab_enhance = EnhanceTab(notebook)
    tab_train = TrainTab(notebook)

    notebook.add(tab_generate, text="Генерация изображений")
    notebook.add(tab_enhance, text="Улучшение изображений")
    notebook.add(tab_train, text="Обучение модели")

    root.mainloop()
