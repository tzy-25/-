import sys
import json
from pathlib import Path
from threading import Thread

import torch
import numpy as np
from PIL import Image, ImageTk
import torchvision.transforms.functional as TF

from tkinterdnd2 import TkinterDnD
import tkinter as tk
from tkinter import filedialog, messagebox

from model import UNet


class PedestrianDemo:
    """GUI demo for pedestrian segmentation — drag & drop or button to predict."""

    def __init__(self, model_path=None):
        self.root = TkinterDnD.Tk()
        self.root.title("行人区域识别系统 — 拖拽图片即可预测")
        self.root.geometry("1200x600")
        self.root.configure(bg="#2b2b2b")

        self.project_dir = Path(__file__).resolve().parent
        self.predictions_dir = self.project_dir / "predictions"
        self.predictions_dir.mkdir(exist_ok=True)

        # Model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if model_path is None:
            model_path = self.project_dir / "best_model.pth"
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        first_conv_shape = checkpoint["model_state_dict"]["inc.double_conv.0.weight"].shape
        self.model = UNet(n_channels=3, n_classes=1, base_channels=first_conv_shape[0]).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.current_image = None
        self.current_result = None
        self.current_image_path = None

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    # ── UI ───────────────────────────────────────────────────
    def _build_ui(self):
        # Toolbar
        toolbar = tk.Frame(self.root, bg="#1e1e1e", height=50)
        toolbar.pack(side=tk.TOP, fill=tk.X)
        toolbar.pack_propagate(False)

        btn = {"bg": "#3a3a3a", "fg": "#ffffff", "font": ("Microsoft YaHei", 11),
               "relief": tk.FLAT, "padx": 16, "pady": 8, "cursor": "hand2",
               "activebackground": "#505050", "activeforeground": "#ffffff"}

        tk.Button(toolbar, text="📂 打开图片", command=self._open_image, **btn).pack(side=tk.LEFT, padx=(10, 5), pady=9)
        self.predict_btn = tk.Button(toolbar, text="🔍 预测", command=self._run_predict, state=tk.DISABLED, **btn)
        self.predict_btn.pack(side=tk.LEFT, padx=5, pady=9)
        tk.Button(toolbar, text="💾 保存结果", command=self._save_result, **btn).pack(side=tk.LEFT, padx=5, pady=9)

        self.status_label = tk.Label(toolbar, text="  拖拽图片到窗口即可自动预测  |  Device: " + self.device.upper(),
                                     bg="#1e1e1e", fg="#888888", font=("Microsoft YaHei", 9))
        self.status_label.pack(side=tk.RIGHT, padx=15)

        # Main area — drop target
        main = tk.Frame(self.root, bg="#2b2b2b")
        main.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Left: original
        left_frame = tk.Frame(main, bg="#2b2b2b")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        tk.Label(left_frame, text="原图", bg="#2b2b2b", fg="#cccccc",
                 font=("Microsoft YaHei", 12, "bold")).pack(pady=(0, 5))
        self.left_canvas = tk.Canvas(left_frame, bg="#1e1e1e", highlightthickness=0)
        self.left_canvas.pack(fill=tk.BOTH, expand=True)

        # Right: prediction
        right_frame = tk.Frame(main, bg="#2b2b2b")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        tk.Label(right_frame, text="预测结果 — 红色区域 = 行人", bg="#2b2b2b", fg="#cccccc",
                 font=("Microsoft YaHei", 12, "bold")).pack(pady=(0, 5))
        self.right_canvas = tk.Canvas(right_frame, bg="#1e1e1e", highlightthickness=0)
        self.right_canvas.pack(fill=tk.BOTH, expand=True)

        # Bottom
        self.info_label = tk.Label(self.root, text="行人占比: --",
                                   bg="#2b2b2b", fg="#aaaaaa", font=("Microsoft YaHei", 10))
        self.info_label.pack(side=tk.BOTTOM, pady=8)

        # Register drop target on the whole window
        self.root.drop_target_register("*")
        self.root.dnd_bind("<<Drop>>", self._on_drop)

    # ── Drop handler ─────────────────────────────────────────
    def _on_drop(self, event):
        """Called when files are dropped onto the window."""
        # tkinterdnd2 passes file paths in event.data (may be JSON or space-separated)
        raw = event.data.strip()
        # Handle curly-brace-wrapped paths (tkinterdnd2 Windows format)
        if raw.startswith("{"):
            paths = []
            i = 0
            while i < len(raw):
                if raw[i] == "{":
                    end = raw.index("}", i)
                    paths.append(raw[i + 1:end])
                    i = end + 2  # skip "} "
                else:
                    i += 1
        else:
            paths = raw.split()

        if not paths:
            return
        self._load_image_file(paths[0])

    # ── Load & predict ──────────────────────────────────────
    def _load_image_file(self, path):
        path = Path(path)
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            messagebox.showwarning("不支持", f"不支持的格式: {path.suffix}")
            return

        self.current_image_path = path
        self.current_image = Image.open(path).convert("RGB")
        self.current_result = None
        self._show_image(self.current_image, self.left_canvas)
        self.right_canvas.delete("all")
        self.info_label.config(text=f"{path.name}  |  尺寸: {self.current_image.size[0]}x{self.current_image.size[1]}")
        self.predict_btn.config(state=tk.NORMAL)

        # Auto predict on drop
        self._do_predict(auto_save=True)

    def _load_image_dialog(self, path):
        path = Path(path)
        self.current_image_path = path
        self.current_image = Image.open(path).convert("RGB")
        self.current_result = None
        self._show_image(self.current_image, self.left_canvas)
        self.right_canvas.delete("all")
        self.info_label.config(text=f"{path.name}  |  尺寸: {self.current_image.size[0]}x{self.current_image.size[1]}")
        self.predict_btn.config(state=tk.NORMAL)

    # ── Button actions ──────────────────────────────────────
    def _open_image(self):
        path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]
        )
        if path:
            self._load_image_dialog(path)

    def _run_predict(self):
        if self.current_image is None:
            return
        self._do_predict(auto_save=False)

    def _do_predict(self, auto_save=False):
        self.status_label.config(text="  预测中...")
        self.predict_btn.config(state=tk.DISABLED)
        self.root.update()

        def worker():
            result = self._predict(self.current_image)
            self.current_result = result
            if auto_save and self.current_image_path:
                save_path = self.predictions_dir / f"{self.current_image_path.stem}_result.png"
                result["overlay"].save(save_path)
                self.root.after(0, lambda: self._show_done(result, save_path))
            else:
                self.root.after(0, lambda: self._show_done(result, None))

        Thread(target=worker, daemon=True).start()

    def _predict(self, image):
        original = np.array(image)
        img_tensor = TF.resize(image, (256, 256), interpolation=TF.InterpolationMode.BILINEAR)
        img_tensor = TF.to_tensor(img_tensor)
        img_tensor = TF.normalize(img_tensor, mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225])
        img_tensor = img_tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(img_tensor)
            pred_prob = torch.sigmoid(logits).squeeze().cpu().numpy()
            pred_mask = (pred_prob > 0.5).astype(np.float32)

        mask_img = Image.fromarray((pred_mask * 255).astype(np.uint8))
        mask_img = mask_img.resize((original.shape[1], original.shape[0]), Image.NEAREST)
        pred_mask_full = np.array(mask_img).astype(np.float32) / 255.0

        # Filter small blobs
        try:
            from scipy import ndimage
            labeled, nf = ndimage.label(pred_mask_full > 0.5)
            for lid in range(1, nf + 1):
                if (labeled == lid).sum() < 500:
                    pred_mask_full[labeled == lid] = 0
        except ImportError:
            pass

        base = original.astype(np.float32) / 255.0
        red = np.zeros_like(base)
        red[:, :, 0] = 1.0
        alpha = 0.45
        mask_3ch = np.stack([pred_mask_full] * 3, axis=-1)
        overlay = base * (1 - alpha * mask_3ch) + red * (alpha * mask_3ch)
        overlay = (np.clip(overlay, 0, 1) * 255).astype(np.uint8)
        ped_ratio = pred_mask_full.mean() * 100
        return {"overlay": Image.fromarray(overlay), "ratio": ped_ratio}

    def _show_done(self, result, save_path):
        self._show_image(result["overlay"], self.right_canvas)
        extra = f"  |  已保存: {save_path.name}" if save_path else ""
        self.info_label.config(text=f"行人占比: {result['ratio']:.1f}%{extra}")
        self.status_label.config(text="  完成  |  Device: " + self.device.upper())
        self.predict_btn.config(state=tk.NORMAL)

    def _show_image(self, img, canvas):
        canvas.delete("all")
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        if cw < 10:
            cw, ch = 500, 450
        ratio = min(cw / img.width, ch / img.height)
        new_w, new_h = int(img.width * ratio), int(img.height * ratio)
        display = img.resize((new_w, new_h), Image.LANCZOS)
        self._tk_img_ref = ImageTk.PhotoImage(display)
        if canvas == self.left_canvas:
            self._tk_left = self._tk_img_ref
        else:
            self._tk_right = self._tk_img_ref
        canvas.create_image(cw // 2, ch // 2, image=self._tk_img_ref, anchor=tk.CENTER)

    def _save_result(self):
        if self.current_result is None:
            messagebox.showwarning("提示", "请先预测再保存")
            return
        path = filedialog.asksaveasfilename(
            title="保存结果", defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg")]
        )
        if path:
            self.current_result["overlay"].save(path)
            self.status_label.config(text=f"  已保存: {Path(path).name}")

    def _on_close(self):
        self.root.destroy()


if __name__ == "__main__":
    PedestrianDemo()
