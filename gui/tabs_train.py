import threading
import tkinter as tk
from tkinter import ttk, messagebox

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from model.diffusion_gan import train_model


class TrainTab(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)

        ttk.Label(
            self,
            text="Обучение модели Diffusion-GAN",
            font=("Segoe UI", 14),
        ).pack(pady=10)

        btn_row = ttk.Frame(self)
        btn_row.pack(pady=5)
        self.btn_start = ttk.Button(btn_row, text="Начать обучение", command=self.on_start)
        self.btn_start.pack(side="left", padx=5)
        self.btn_stop = ttk.Button(btn_row, text="Остановить обучение", command=self.on_stop, state="disabled")
        self.btn_stop.pack(side="left", padx=5)

        self.progress = ttk.Progressbar(self, length=520, mode="determinate", maximum=100, value=0)
        self.progress.pack(pady=8)

        self._last_fid = None
        self._best_fid = None
        stat = ttk.Frame(self)
        stat.pack(fill="x", padx=12, pady=(0, 6))
        self._fid_status = ttk.Label(
            stat,
            text=(
                "Эпоха: —  |  Loss (G): —  |  FID за эпоху: —  |  "
                "Последний FID: —  |  Лучший FID: —\n"
                "(FID на валидации считается каждые 5 эпох)"
            ),
            anchor="center",
            justify="center",
            wraplength=1040,
        )
        self._fid_status.pack(fill="x")

        def _sync_fid_wrap(_event=None):
            w = stat.winfo_width()
            if w > 1:
                self._fid_status.configure(wraplength=max(160, w - 8))

        stat.bind("<Configure>", _sync_fid_wrap)
        self.after_idle(_sync_fid_wrap)

        paned = ttk.PanedWindow(self, orient=tk.VERTICAL)
        paned.pack(expand=True, fill="both", padx=8, pady=4)

        log_frame = ttk.Frame(paned)
        paned.add(log_frame, weight=1)
        ttk.Label(log_frame, text="Журнал").pack(anchor="w")
        self.log = tk.Text(log_frame, height=12, wrap="word")
        self.log.pack(expand=True, fill="both")

        plot_frame = ttk.Frame(paned)
        paned.add(plot_frame, weight=2)
        ttk.Label(
            plot_frame,
            text="Графики обучения (обновляются после каждой эпохи; FID — по точкам валидации)",
        ).pack(anchor="w")

        self._figure = Figure(figsize=(6.5, 5.0), dpi=100)
        self._figure.subplots_adjust(left=0.1, right=0.95, top=0.92, bottom=0.1, hspace=0.35)
        self._canvas = FigureCanvasTkAgg(self._figure, master=plot_frame)
        self._canvas.get_tk_widget().pack(expand=True, fill="both")

        self._training_thread = None
        self._stop_event: Optional[threading.Event] = None
        self._pending_progress = 0
        self._progress_flush_scheduled = False
        self._plot_placeholder()

    def _plot_placeholder(self):
        self._figure.clear()
        ax = self._figure.add_subplot(111)
        ax.set_axis_off()
        ax.text(
            0.5,
            0.5,
            "После обучения здесь появятся графики потерь и FID",
            ha="center",
            va="center",
            fontsize=11,
            transform=ax.transAxes,
        )
        self._canvas.draw_idle()

    def on_start(self):
        if self._training_thread is not None and self._training_thread.is_alive():
            messagebox.showinfo("Обучение", "Обучение уже запущено.")
            return

        self.log.delete("1.0", "end")
        self._log("Старт обучения...\n")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._log(f"Используем устройство: {device}\n")

        lr = 1e-4
        self._stop_event = threading.Event()
        config = {
            "data_root": "data",
            "batch_size": 1,
            "epochs": 10,
            "image_size": 128,
            "timesteps": 100,
            "lr_g": lr * 0.1,
            "lr_d": lr,
            "lambda_perc": 0.5,
            "lambda_uccl": 0.5,
            "device": device,
            "save_dir": "checkpoints",
            "callback": self._training_callback,
            "step_callback": self._step_callback,
            "stop_event": self._stop_event,
            "training_init_callback": self._training_init_callback,
            "epoch_end_callback": self._epoch_end_callback,
        }

        self._last_fid = None
        self._best_fid = None
        self._fid_status.config(
            text=(
                "Эпоха: —  |  Loss (G): —  |  FID за эпоху: —  |  "
                "Последний FID: —  |  Лучший FID: —\n"
                "(FID на валидации считается каждые 5 эпох)"
            ),
        )

        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.progress["value"] = 0
        self.progress["maximum"] = 100

        self._training_thread = threading.Thread(
            target=self._run_training,
            args=(config,),
            daemon=True,
        )
        self._training_thread.start()

    def on_stop(self):
        if self._stop_event is not None:
            self._stop_event.set()
            self._log("Запрошена остановка (после текущей итерации)...\n")

    def _training_init_callback(self, epochs, steps_per_epoch, total_steps):
        def go():
            self.progress["maximum"] = max(1, int(total_steps))
            self.progress["value"] = 0
            self._log(
                f"План: {epochs} эпох × {steps_per_epoch} итераций = "
                f"{total_steps} шагов (прогресс по итерациям).\n"
            )

        self.after(0, go)

    def _step_callback(self, global_step, total_steps, loss_g, d_loss, epoch, step_in_epoch):
        self._pending_progress = min(int(global_step), int(total_steps))

        def schedule_flush():
            if self._progress_flush_scheduled:
                return
            self._progress_flush_scheduled = True

            def flush():
                self._progress_flush_scheduled = False
                mx = int(self.progress["maximum"]) or 1
                self.progress["value"] = min(self._pending_progress, mx)

            self.after(0, flush)

        schedule_flush()

    def _run_training(self, config):
        try:
            self._log("Загрузка датасетов...\n")
            self._log("Инициализация чистого Diffusion-GAN...\n")

            history = train_model(config)

            status = history.get("status", "done")
            if history.get("stopped"):
                self._log("Обучение остановлено пользователем.\n")
            else:
                self._log("Обучение завершено.\n")
            self._log(f"Статус: {status}, лучший FID: {history.get('best_fid', '—')}\n")
            self._log("Чекпоинт лучшей модели (по FID): checkpoints/checkpoint_best.pt\n")

            self._save_plots(history)
            self._log("Графики сохранены: loss.png, fid.png, training_curves.png\n")
            self.after(0, lambda h=history.copy(): self._embed_plots(h))

        except Exception as e:
            self._log(f"Ошибка во время обучения: {e}\n")
            messagebox.showerror("Ошибка обучения", str(e))

        finally:
            def restore_buttons():
                self.btn_start.config(state="normal")
                self.btn_stop.config(state="disabled")
                self._stop_event = None

            self.after(0, restore_buttons)

    def _training_callback(self, epoch, total_epochs, loss, fid):
        def update():
            if fid is not None:
                self._last_fid = float(fid)
                if self._best_fid is None or self._last_fid < self._best_fid:
                    self._best_fid = self._last_fid
            fid_epoch_txt = f"{fid:.2f}" if fid is not None else "—"
            last_txt = f"{self._last_fid:.2f}" if self._last_fid is not None else "—"
            best_txt = f"{self._best_fid:.2f}" if self._best_fid is not None else "—"
            self._fid_status.config(
                text=(
                    f"Эпоха {epoch}/{total_epochs}  |  Loss (G): {loss:.4f}  |  "
                    f"FID за эпоху: {fid_epoch_txt}  |  Последний FID: {last_txt}  |  Лучший FID: {best_txt}\n"
                    f"(FID на валидации считается каждые 5 эпох)"
                ),
            )
            fid_log = f"{fid:.2f}" if fid is not None else "— (не эта эпоха)"
            self._log(f"Эпоха {epoch}/{total_epochs} | Loss: {loss:.4f} | FID: {fid_log}\n")

        self.after(0, update)

    def _epoch_end_callback(self, snap):
        """Обновление графиков в главном потоке после каждой эпохи."""

        def go():
            self._embed_plots(snap)

        self.after(0, go)

    def _save_plots(self, history):
        loss_ep = history.get("loss") or []
        fid_ep = np.asarray(history.get("fid") or [], dtype=float)
        it_loss = history.get("iter_loss") or []
        it_d = history.get("iter_d_loss") or []

        # --- Файл 1: эпохи (классика для отчёта) ---
        fig1, ax1 = plt.subplots(figsize=(7, 4), dpi=150)
        if loss_ep:
            ax1.plot(range(1, len(loss_ep) + 1), loss_ep, "b-o", markersize=4, lw=1.2, label="Loss G (среднее за эпоху)")
        ax1.set_xlabel("Эпоха")
        ax1.set_ylabel("Loss")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper right")
        fig1.tight_layout()
        fig1.savefig("loss.png")
        plt.close(fig1)

        fig2, axf = plt.subplots(figsize=(7, 4), dpi=150)
        if fid_ep.size:
            ok = np.isfinite(fid_ep)
            if ok.any():
                xs = np.arange(1, len(fid_ep) + 1)[ok]
                axf.plot(xs, fid_ep[ok], "r-s", markersize=5, lw=1.2, label="FID (валидация)")
            else:
                axf.text(0.5, 0.5, "FID ещё не считался (эпохи без оценки)", ha="center", va="center", transform=axf.transAxes)
        axf.set_xlabel("Эпоха")
        axf.set_ylabel("FID")
        axf.grid(True, alpha=0.3)
        axf.legend(loc="upper right")
        fig2.tight_layout()
        fig2.savefig("fid.png")
        plt.close(fig2)

        # --- Файл 2: сводный плакат для ТЗ (итерации + эпохи + FID) ---
        fig, axes = plt.subplots(3, 1, figsize=(8, 9), dpi=150, constrained_layout=True)

        if it_loss:
            n = len(it_loss)
            cap = 12_000
            if n > cap:
                step = max(1, n // cap)
                y = np.asarray(it_loss[::step], dtype=float)
                x = np.linspace(1, n, num=len(y))
            else:
                y = np.asarray(it_loss, dtype=float)
                x = np.arange(1, len(y) + 1)
            axes[0].plot(x, y, color="#1f77b4", lw=0.8, alpha=0.9, label="Loss G")
            if it_d:
                nd = len(it_d)
                if nd > cap:
                    step = max(1, nd // cap)
                    yd = np.asarray(it_d[::step], dtype=float)
                    xd = np.linspace(1, nd, num=len(yd))
                else:
                    yd = np.asarray(it_d, dtype=float)
                    xd = np.arange(1, len(yd) + 1)
                axes[0].plot(xd, yd, color="#ff7f0e", lw=0.7, alpha=0.75, label="Loss D")
            axes[0].set_title("Потери по итерациям")
            axes[0].set_xlabel("Итерация")
            axes[0].set_ylabel("Loss")
            axes[0].grid(True, alpha=0.25)
            axes[0].legend(loc="upper right", fontsize=8)
        else:
            axes[0].text(0.5, 0.5, "Нет данных по итерациям", ha="center", va="center", transform=axes[0].transAxes)

        if loss_ep:
            axes[1].plot(range(1, len(loss_ep) + 1), loss_ep, "go-", markersize=4)
            axes[1].set_title("Средний loss генератора по эпохам")
            axes[1].set_xlabel("Эпоха")
            axes[1].set_ylabel("Loss")
            axes[1].grid(True, alpha=0.25)
        else:
            axes[1].text(0.5, 0.5, "Нет данных по эпохам", ha="center", va="center", transform=axes[1].transAxes)

        if fid_ep.size and np.isfinite(fid_ep).any():
            ok = np.isfinite(fid_ep)
            xs = np.arange(1, len(fid_ep) + 1)[ok]
            axes[2].plot(xs, fid_ep[ok], "rs-", markersize=4)
            axes[2].set_title("FID на валидации (каждые 5 эпох)")
            axes[2].set_xlabel("Эпоха")
            axes[2].set_ylabel("FID")
            axes[2].grid(True, alpha=0.25)
        else:
            axes[2].text(0.5, 0.5, "FID не оценивался", ha="center", va="center", transform=axes[2].transAxes)

        fig.savefig("training_curves.png")
        plt.close(fig)

    def _embed_plots(self, history):
        """Отрисовка тех же кривых внутри окна."""
        loss_ep = history.get("loss") or []
        fid_ep = np.asarray(history.get("fid") or [], dtype=float)
        it_loss = history.get("iter_loss") or []
        it_d = history.get("iter_d_loss") or []

        self._figure.clear()
        gs = self._figure.add_gridspec(3, 1, hspace=0.35)

        ax0 = self._figure.add_subplot(gs[0, 0])
        if it_loss:
            n = len(it_loss)
            cap = 8000
            if n > cap:
                step = max(1, n // cap)
                y = np.asarray(it_loss[::step], dtype=float)
                x = np.linspace(1, n, num=len(y))
            else:
                y = np.asarray(it_loss, dtype=float)
                x = np.arange(1, len(y) + 1)
            ax0.plot(x, y, lw=0.7, color="#1f77b4", label="G")
            if it_d:
                nd = len(it_d)
                if nd > cap:
                    step = max(1, nd // cap)
                    yd = np.asarray(it_d[::step], dtype=float)
                    xd = np.linspace(1, nd, num=len(yd))
                else:
                    yd = np.asarray(it_d, dtype=float)
                    xd = np.arange(1, len(yd) + 1)
                ax0.plot(xd, yd, lw=0.6, color="#ff7f0e", alpha=0.8, label="D")
            ax0.set_title("Потери по итерациям")
            ax0.set_xlabel("Итерация")
            ax0.legend(loc="upper right", fontsize=7)
            ax0.grid(True, alpha=0.25)
        else:
            ax0.text(0.5, 0.5, "Нет итерационных loss", ha="center", va="center", transform=ax0.transAxes)

        ax1 = self._figure.add_subplot(gs[1, 0])
        if loss_ep:
            ax1.plot(range(1, len(loss_ep) + 1), loss_ep, "g-o", markersize=3)
            ax1.set_title("Loss по эпохам")
            ax1.set_xlabel("Эпоха")
            ax1.grid(True, alpha=0.25)
        else:
            ax1.text(0.5, 0.5, "Нет эпох", ha="center", va="center", transform=ax1.transAxes)

        ax2 = self._figure.add_subplot(gs[2, 0])
        if fid_ep.size and np.isfinite(fid_ep).any():
            ok = np.isfinite(fid_ep)
            xs = np.arange(1, len(fid_ep) + 1)[ok]
            ax2.plot(xs, fid_ep[ok], "r-s", markersize=3)
            ax2.set_title("FID")
            ax2.set_xlabel("Эпоха")
            ax2.grid(True, alpha=0.25)
        else:
            ax2.text(0.5, 0.5, "FID нет", ha="center", va="center", transform=ax2.transAxes)

        self._figure.suptitle("Визуализация обучения", fontsize=11)
        self._canvas.draw_idle()

    def _log(self, text: str):
        def append():
            self.log.insert("end", text)
            self.log.see("end")

        self.after(0, append)
