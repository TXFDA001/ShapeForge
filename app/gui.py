"""Tkinter front end.

The simple flow is the whole point: Import -> preview -> Cancel / OK -> a .csh
file lands on disk. Everything else lives in a collapsible Options strip.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageGrab, ImageTk

from . import csh, tracer

PREVIEW_MAX = 1500
EXPORT_MAX_SIDE = 2500
if getattr(sys, "frozen", False):
    # Packaged app: keep exports and the default save folder next to the exe.
    ROOT = Path(sys.executable).resolve().parent
else:
    ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
IMAGE_TYPES = "*.png *.jpg *.jpeg *.webp *.gif *.bmp *.tif *.tiff"
TARGET_LABELS = {
    "White": "white",
    "Black": "black",
    "Picked colour": "colour",
    "Alpha channel": "alpha",
}
MODE_LABELS = ("Result", "Mask", "Original + outline")
OUTLINE = "#0aa2ff"
SETTINGS_PATH = Path(os.environ.get("APPDATA") or Path.home()) / "ShapeForge" / "settings.json"


def _load_settings() -> dict:
    """Small user settings file (currently just the theme)."""
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_settings(data: dict) -> None:
    try:
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass

LIGHT = {
    "bg": "#eceef3",
    "card": "#ffffff",
    "text": "#111827",
    "body": "#374151",
    "muted": "#6b7280",
    "hint": "#9aa1ad",
    "border": "#d8dbe3",
    "canvas": "#f8f9fb",
    "field": "#ffffff",
    "trough": "#e5e7eb",
    "primary": "#1a73e8",
    "primary_active": "#1668d0",
    "button": "#111827",
    "button_active": "#000000",
    "secondary": "#f3f4f6",
    "secondary_active": "#e5e7eb",
    "secondary_fg": "#111827",
    "cancel": "#e5e7eb",
    "cancel_active": "#d1d5db",
    "cancel_fg": "#111827",
    "disabled": "#9aa1ad",
    "status": "#374151",
    "result_bg": (248, 248, 248),
    "result_fill": (32, 36, 48),
    "mask_bg": (248, 248, 248),
    "mask_fill": (0, 0, 0),
}

DARK = {
    "bg": "#15181e",
    "card": "#1e222b",
    "text": "#e7eaf0",
    "body": "#c7cedb",
    "muted": "#98a1b2",
    "hint": "#6b7484",
    "border": "#2f3542",
    "canvas": "#12151a",
    "field": "#161a21",
    "trough": "#2b313c",
    "primary": "#2f7fe8",
    "primary_active": "#4a92f2",
    "button": "#3a4252",
    "button_active": "#48526a",
    "secondary": "#262c37",
    "secondary_active": "#313846",
    "secondary_fg": "#dfe4ec",
    "cancel": "#2a303b",
    "cancel_active": "#333a48",
    "cancel_fg": "#e7eaf0",
    "disabled": "#5b6472",
    "status": "#c3cad6",
    "result_bg": (18, 21, 26),
    "result_fill": (232, 236, 243),
    "mask_bg": (14, 16, 20),
    "mask_fill": (255, 255, 255),
}


def _flatten(subpath: csh.SubPath, steps: int = 14) -> list[tuple[float, float]]:
    """Pixel-space polyline for drawing (and for eyeballing the curve)."""
    knots = subpath.knots
    count = len(knots)
    points: list[tuple[float, float]] = []
    for i in range(count):
        p0 = knots[i].anchor
        p1 = knots[i].forward
        p2 = knots[(i + 1) % count].back
        p3 = knots[(i + 1) % count].anchor
        for step in range(steps):
            t = step / steps
            s = 1.0 - t
            x = s**3 * p0[0] + 3 * s * s * t * p1[0] + 3 * t * t * s * p2[0] + t**3 * p3[0]
            y = s**3 * p0[1] + 3 * s * s * t * p1[1] + 3 * t * t * s * p2[1] + t**3 * p3[1]
            points.append((x, y))
    return points


class ShapeForge(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("ShapeForge — image to Photoshop shape")
        self.settings = _load_settings()
        self.dark = bool(self.settings.get("dark", False))
        self.t = DARK if self.dark else LIGHT
        self.configure(bg=self.t["bg"])

        self.source: Image.Image | None = None
        self._base: Image.Image | None = None
        self._mask: np.ndarray | None = None
        self._subpaths: list[csh.SubPath] = []
        self._photo: ImageTk.PhotoImage | None = None
        self._job: str | None = None
        self._resize_job: str | None = None
        self._zoom = 1.0
        self._pan = (0.0, 0.0)
        self._fit = 1.0
        self._view = (0.0, 0.0, 1.0, 1.0)
        self._pick_colour: tuple[int, int, int] = (255, 255, 255)
        self._picking = False
        self._ready = False

        self.target_var = tk.StringVar(value="White")
        self.mode_var = tk.StringVar(value="Result")
        self.name_var = tk.StringVar(value="Shape")
        self.file_var = tk.StringVar(value="No image loaded")
        self.status_var = tk.StringVar(value="Import an image to begin.")
        self.auto_var = tk.BooleanVar(value=True)
        self.svg_var = tk.BooleanVar(value=False)
        self.tol_var = tk.IntVar(value=32)
        self.detail_var = tk.DoubleVar(value=tracer.TraceOptions().detail)
        self.speck_var = tk.IntVar(value=tracer.TraceOptions().speck)
        self.gaps_var = tk.IntVar(value=0)
        self.simplify_var = tk.DoubleVar(value=tracer.TraceOptions().simplify)

        self._build()
        self._ready = True
        self._place_window()

        self.bind_all("<Control-v>", lambda _event: self.paste())
        self.bind_all("<Control-V>", lambda _event: self.paste())
        self.bind_all("<Escape>", lambda _event: self.cancel())
        self.bind_all("<Control-o>", lambda _event: self.import_image())
        self.protocol("WM_DELETE_WINDOW", self.cancel)

    # -- window ------------------------------------------------------------
    def _place_window(self) -> None:
        """Open at a comfortable size, centred, rather than filling the screen."""
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        width = min(1000, max(820, int(screen_w * 0.60)), screen_w)
        height = min(720, max(540, int(screen_h * 0.66)), screen_h)
        x = max(0, (screen_w - width) // 2)
        y = max(0, (screen_h - height) // 3)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(min(820, width), min(520, height))

    # -- theme -------------------------------------------------------------
    def set_theme(self, dark: bool) -> None:
        if dark == self.dark:
            return
        self.dark = dark
        self.t = DARK if dark else LIGHT
        self.settings["dark"] = dark
        _save_settings(self.settings)
        self._rebuild()

    def _rebuild(self) -> None:
        """Recreate the widget tree with the current palette, keeping state."""
        options_open = bool(self.options_frame.winfo_manager())
        if self._job:
            self.after_cancel(self._job)
            self._job = None
        if self._resize_job:
            self.after_cancel(self._resize_job)
            self._resize_job = None
        self._ready = False
        for child in self.winfo_children():
            child.destroy()
        self.configure(bg=self.t["bg"])
        self._build()
        if options_open:
            self.options_frame.pack(fill="x", after=self.options_button.master)
            self.options_button.configure(text="▾ Options")
        self._ready = True
        self.update_idletasks()
        self._render_cached()

    def _style_ttk(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:  # pragma: no cover - every normal Tk has clam
            pass
        t = self.t
        style.configure(
            "TCombobox",
            fieldbackground=t["field"],
            background=t["secondary"],
            foreground=t["text"],
            arrowcolor=t["body"],
            bordercolor=t["border"],
            lightcolor=t["border"],
            darkcolor=t["border"],
            selectbackground=t["field"],
            selectforeground=t["text"],
            padding=4,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", t["field"]), ("disabled", t["bg"])],
            foreground=[("readonly", t["text"]), ("disabled", t["disabled"])],
            selectbackground=[("readonly", t["field"])],
            selectforeground=[("readonly", t["text"])],
            background=[("readonly", t["secondary"])],
            arrowcolor=[("readonly", t["body"])],
        )
        # The dropdown list is a plain Tk listbox, styled through options.
        self.option_add("*TCombobox*Listbox.background", t["field"])
        self.option_add("*TCombobox*Listbox.foreground", t["text"])
        self.option_add("*TCombobox*Listbox.selectBackground", t["primary"])
        self.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

    # -- layout ----------------------------------------------------------
    def _build(self) -> None:
        t = self.t
        self._style_ttk()

        header = tk.Frame(self, bg=t["card"], padx=18, pady=12)
        header.pack(fill="x")

        tk.Label(
            header,
            text="ShapeForge",
            bg=t["card"],
            fg=t["text"],
            font=("Segoe UI Semibold", 15),
        ).pack(side="left")
        tk.Label(
            header,
            text="import an image, get a .csh you can load in Photoshop",
            bg=t["card"],
            fg=t["muted"],
            font=("Segoe UI", 9),
        ).pack(side="left", padx=(10, 0))

        self.export_button = tk.Button(
            header,
            text="OK — Export .csh",
            command=self.export,
            font=("Segoe UI Semibold", 10),
            bg=t["primary"],
            fg="white",
            activebackground=t["primary_active"],
            activeforeground="white",
            relief="flat",
            padx=16,
            pady=6,
            cursor="hand2",
            state="disabled" if self.source is None else "normal",
            disabledforeground="#ffffff",
        )
        self.export_button.pack(side="right")
        tk.Button(
            header,
            text="Cancel",
            command=self.cancel,
            font=("Segoe UI", 10),
            bg=t["cancel"],
            fg=t["cancel_fg"],
            activebackground=t["cancel_active"],
            activeforeground=t["cancel_fg"],
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(0, 8))
        tk.Button(
            header,
            text="Import Image…",
            command=self.import_image,
            font=("Segoe UI Semibold", 10),
            bg=t["button"],
            fg="white",
            activebackground=t["button_active"],
            activeforeground="white",
            relief="flat",
            padx=16,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(0, 8))
        tk.Button(
            header,
            text="Paste (Ctrl+V)",
            command=self.paste,
            font=("Segoe UI", 9),
            bg=t["secondary"],
            fg=t["secondary_fg"],
            activebackground=t["secondary_active"],
            activeforeground=t["secondary_fg"],
            relief="flat",
            padx=10,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(0, 8))
        self.theme_button = tk.Button(
            header,
            text="Light mode" if self.dark else "Dark mode",
            command=lambda: self.set_theme(not self.dark),
            font=("Segoe UI", 9),
            bg=t["secondary"],
            fg=t["secondary_fg"],
            activebackground=t["secondary_active"],
            activeforeground=t["secondary_fg"],
            relief="flat",
            padx=10,
            pady=6,
            cursor="hand2",
        )
        self.theme_button.pack(side="right", padx=(0, 8))

        strip = tk.Frame(self, bg=t["bg"], padx=18, pady=6)
        strip.pack(fill="x")
        self.options_button = tk.Button(
            strip,
            text="▸ Options",
            command=self.toggle_options,
            font=("Segoe UI", 9),
            bg=t["bg"],
            fg=t["body"],
            activebackground=t["bg"],
            activeforeground=t["text"],
            relief="flat",
            cursor="hand2",
            padx=2,
        )
        self.options_button.pack(side="left")
        tk.Label(strip, textvariable=self.file_var, bg=t["bg"], fg=t["muted"], font=("Segoe UI", 9)).pack(
            side="right"
        )

        self.options_frame = tk.Frame(self, bg=t["card"], padx=16, pady=12)
        self._build_options(self.options_frame)

        body = tk.Frame(self, bg=t["bg"], padx=18, pady=0)
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(
            body,
            bg=t["canvas"],
            highlightthickness=1,
            highlightbackground=t["border"],
            bd=0,
            cursor="arrow",
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Button-4>", self._on_wheel)
        self.canvas.bind("<Button-5>", self._on_wheel)
        self._render_cached()

        footer = tk.Frame(self, bg=t["bg"], padx=18, pady=10)
        footer.pack(fill="x")
        tk.Label(
            footer,
            textvariable=self.status_var,
            bg=t["bg"],
            fg=t["status"],
            font=("Segoe UI", 9),
        ).pack(side="left")
        tk.Label(
            footer,
            text="scroll to zoom  ·  Photoshop → Custom Shape tool → shape picker → gear → Load Shapes…",
            bg=t["bg"],
            fg=t["muted"],
            font=("Segoe UI", 8),
        ).pack(side="right")

    def _build_options(self, parent: tk.Frame) -> None:
        t = self.t
        parent.columnconfigure(1, weight=1)
        parent.columnconfigure(3, weight=1)

        def label(row: int, column: int, text: str) -> None:
            tk.Label(parent, text=text, bg=t["card"], fg=t["body"], font=("Segoe UI", 9)).grid(
                row=row, column=column, sticky="w", padx=(0, 8), pady=3
            )

        target = ttk.Combobox(
            parent,
            textvariable=self.target_var,
            values=list(TARGET_LABELS),
            state="readonly",
            width=16,
        )
        target.grid(row=0, column=1, sticky="w", pady=3)
        target.bind("<<ComboboxSelected>>", lambda _e: self.queue_preview())
        label(0, 0, "Target")

        pick_row = tk.Frame(parent, bg=t["card"])
        pick_row.grid(row=0, column=2, columnspan=2, sticky="w", padx=(16, 0))
        self.swatch = tk.Label(
            pick_row,
            text="   ",
            bg="#ffffff",
            relief="solid",
            bd=1,
            highlightbackground=t["border"],
        )
        self.swatch.pack(side="left")
        tk.Button(
            pick_row,
            text="Pick colour on preview",
            command=self.start_picking,
            font=("Segoe UI", 8),
            bg=t["secondary"],
            fg=t["secondary_fg"],
            activebackground=t["secondary_active"],
            activeforeground=t["secondary_fg"],
            relief="flat",
            cursor="hand2",
            padx=8,
        ).pack(side="left", padx=(6, 0))

        tolerance = tk.Scale(
            parent,
            variable=self.tol_var,
            from_=0,
            to=255,
            orient="horizontal",
            bg=t["card"],
            fg=t["text"],
            activebackground=t["card"],
            highlightthickness=0,
            troughcolor=t["trough"],
            bd=0,
            showvalue=True,
            length=200,
            command=lambda _v: self.queue_preview(),
        )
        tolerance.grid(row=1, column=1, sticky="w", pady=3)
        narrow = tk.Checkbutton(
            parent,
            text="auto",
            variable=self.auto_var,
            bg=t["card"],
            fg=t["body"],
            selectcolor=t["field"],
            activebackground=t["card"],
            activeforeground=t["text"],
            font=("Segoe UI", 8),
            command=self._toggle_tolerance,
        )
        narrow.grid(row=1, column=2, sticky="w", padx=(16, 0))
        label(1, 0, "Tolerance")
        self.tolerance_scale = tolerance
        self._toggle_tolerance()

        detail = tk.Scale(
            parent,
            variable=self.detail_var,
            from_=0.0,
            to=1.0,
            resolution=0.01,
            orient="horizontal",
            bg=t["card"],
            fg=t["text"],
            activebackground=t["card"],
            highlightthickness=0,
            troughcolor=t["trough"],
            bd=0,
            length=200,
            command=lambda _v: self.queue_preview(),
        )
        detail.grid(row=1, column=3, sticky="w", pady=3, padx=(0, 0))
        label(1, 2, "Smooth ↔ Detail")

        speck = tk.Scale(
            parent,
            variable=self.speck_var,
            from_=0,
            to=200,
            orient="horizontal",
            bg=t["card"],
            fg=t["text"],
            activebackground=t["card"],
            highlightthickness=0,
            troughcolor=t["trough"],
            bd=0,
            length=200,
            command=lambda _v: self.queue_preview(),
        )
        speck.grid(row=2, column=1, sticky="w", pady=3)
        label(2, 0, "Ignore specks")

        gaps = tk.Scale(
            parent,
            variable=self.gaps_var,
            from_=0,
            to=10,
            orient="horizontal",
            bg=t["card"],
            fg=t["text"],
            activebackground=t["card"],
            highlightthickness=0,
            troughcolor=t["trough"],
            bd=0,
            length=200,
            command=lambda _v: self.queue_preview(),
        )
        gaps.grid(row=2, column=3, sticky="w", pady=3)
        label(2, 2, "Close gaps (px)")

        mode = ttk.Combobox(
            parent,
            textvariable=self.mode_var,
            values=list(MODE_LABELS),
            state="readonly",
            width=16,
        )
        mode.grid(row=3, column=1, sticky="w", pady=3)
        mode.bind("<<ComboboxSelected>>", lambda _e: self._render_cached())
        label(3, 0, "Preview")

        name = tk.Entry(
            parent,
            textvariable=self.name_var,
            width=24,
            font=("Segoe UI", 9),
            bg=t["field"],
            fg=t["text"],
            insertbackground=t["text"],
            relief="solid",
            bd=1,
            highlightthickness=0,
        )
        name.grid(row=3, column=3, sticky="w", pady=3)
        label(3, 2, "Shape name")

        tk.Checkbutton(
            parent,
            text="also save .svg",
            variable=self.svg_var,
            bg=t["card"],
            fg=t["body"],
            selectcolor=t["field"],
            activebackground=t["card"],
            activeforeground=t["text"],
            font=("Segoe UI", 8),
        ).grid(row=4, column=1, sticky="w", pady=3)

        simplify = tk.Scale(
            parent,
            variable=self.simplify_var,
            from_=0.0,
            to=1.0,
            resolution=0.05,
            orient="horizontal",
            bg=t["card"],
            fg=t["text"],
            activebackground=t["card"],
            highlightthickness=0,
            troughcolor=t["trough"],
            bd=0,
            showvalue=True,
            length=200,
            command=lambda _v: self.queue_preview(),
        )
        simplify.grid(row=4, column=3, sticky="w", pady=3)
        label(4, 2, "Fewer points")

    def _toggle_tolerance(self) -> None:
        state = "disabled" if self.auto_var.get() else "normal"
        self.tolerance_scale.configure(
            state=state,
            fg=self.t["disabled"] if state == "disabled" else self.t["text"],
        )
        if self.source is not None:
            self.queue_preview()

    def toggle_options(self) -> None:
        if self.options_frame.winfo_manager():
            self.options_frame.pack_forget()
            self.options_button.configure(text="▸ Options")
        else:
            self.options_frame.pack(fill="x", after=self.options_button.master)
            self.options_button.configure(text="▾ Options")

    # -- image loading ---------------------------------------------------
    def import_image(self) -> None:
        picked = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[("Images", IMAGE_TYPES), ("All files", "*.*")],
        )
        if picked:
            self.load(picked)

    def load(self, path: str) -> None:
        try:
            with Image.open(path) as handle:
                image = handle.copy()
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            messagebox.showerror("Could not open that image", str(exc))
            return
        self.source = image
        stem = re.sub(r"[_\s]+", " ", Path(path).stem).strip() or "Shape"
        self.name_var.set(stem[:64])
        self.file_var.set(f"{Path(path).name}  ({image.width}×{image.height})")
        self.export_button.configure(state="normal")
        self._reset_view()
        self.refresh_preview()

    def paste(self) -> None:
        try:
            data = ImageGrab.grabclipboard()
        except Exception:  # noqa: BLE001 - clipboard may hold anything
            data = None
        if isinstance(data, Image.Image):
            self.source = data
            self.name_var.set("Shape")
            self.file_var.set(f"Clipboard  ({data.width}×{data.height})")
            self.export_button.configure(state="normal")
            self._reset_view()
            self.refresh_preview()
        elif isinstance(data, list) and data:
            self.load(data[0])
        else:
            messagebox.showinfo("Nothing to paste", "Copy an image (or an image file) first, then press Ctrl+V.")

    # -- preview ---------------------------------------------------------
    def options(self, max_side: int) -> tracer.TraceOptions:
        return tracer.TraceOptions(
            target=TARGET_LABELS.get(self.target_var.get(), "white"),
            colour=self._pick_colour,
            tolerance=None if self.auto_var.get() else int(self.tol_var.get()),
            detail=float(self.detail_var.get()),
            speck=int(self.speck_var.get()),
            close_gaps=int(self.gaps_var.get()),
            max_side=max_side,
            simplify=float(self.simplify_var.get()),
        )

    def queue_preview(self) -> None:
        if not self._ready or self.source is None:
            return
        if self._job:
            self.after_cancel(self._job)
        self._job = self.after(160, self.refresh_preview)

    def refresh_preview(self) -> None:
        self._job = None
        if self.source is None:
            return
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            opts = self.options(PREVIEW_MAX)
            base = tracer.prepare_image(self.source, PREVIEW_MAX)
            mask = tracer.build_mask(base, opts)
            subpaths = tracer.trace_mask(mask, opts)
        except Exception as exc:  # noqa: BLE001 - surfaced in the status line
            self.status_var.set(f"Trace failed: {exc}")
            return
        finally:
            self.config(cursor="")
        self._base = base
        self._mask = mask
        self._subpaths = subpaths
        self._render_cached()
        knots = sum(len(sp.knots) for sp in subpaths)
        if subpaths:
            self.status_var.set(
                f"{base.width}×{base.height} source  ·  {len(subpaths)} contour(s)  ·  "
                f"{knots} knots  ·  ready to export"
            )
        else:
            self.status_var.set(
                "Nothing found for this target — try a different Target, or raise Tolerance."
            )

    def _render_cached(self) -> None:
        self._render(self._mask, self._subpaths)

    def _reset_view(self) -> None:
        self._zoom = 1.0
        self._pan = (0.0, 0.0)

    def _on_wheel(self, event: tk.Event) -> str:
        """Zoom the preview in and out around the pointer."""
        if self._base is None:
            return "break"
        delta = int(getattr(event, "delta", 0) or 0)
        if delta == 0:
            delta = 120 if getattr(event, "num", 0) == 4 else -120
        zoom = max(0.2, min(16.0, self._zoom * 1.15 ** (delta / 120.0)))
        if abs(zoom - self._zoom) < 1e-6:
            return "break"

        base = self._base
        canvas_width = max(self.canvas.winfo_width(), 200)
        canvas_height = max(self.canvas.winfo_height(), 200)
        old_scale = self._fit * self._zoom
        new_scale = self._fit * zoom
        # Keep whatever sits under the pointer under the pointer.
        image_x = (event.x - ((canvas_width - base.width * old_scale) / 2.0 + self._pan[0])) / max(
            old_scale, 1e-6
        )
        image_y = (event.y - ((canvas_height - base.height * old_scale) / 2.0 + self._pan[1])) / max(
            old_scale, 1e-6
        )
        self._zoom = zoom
        self._pan = (
            event.x - image_x * new_scale - (canvas_width - base.width * new_scale) / 2.0,
            event.y - image_y * new_scale - (canvas_height - base.height * new_scale) / 2.0,
        )
        self._render_cached()
        return "break"

    def _render(self, mask: np.ndarray | None, subpaths: list[csh.SubPath]) -> None:
        if not self.canvas.winfo_exists():
            return
        self.canvas.delete("all")
        base = self._base
        if base is None:
            width = max(self.canvas.winfo_width(), 200)
            height = max(self.canvas.winfo_height(), 200)
            self.canvas.create_text(
                width / 2,
                height / 2,
                text="Import an image  ·  or paste one with Ctrl+V",
                fill=self.t["hint"],
                font=("Segoe UI", 11),
            )
            return

        mode = self.mode_var.get()
        width, height = base.size
        if mode.startswith("Original"):
            picture = base.convert("RGB").copy()
        else:
            backdrop = self.t["mask_bg"] if mode == "Mask" else self.t["result_bg"]
            ink = self.t["mask_fill"] if mode == "Mask" else self.t["result_fill"]
            pixels = np.empty((height, width, 3), dtype=np.uint8)
            pixels[:] = backdrop
            if mask is not None:
                pixels[mask] = ink
            picture = Image.fromarray(pixels)

        canvas_width = max(self.canvas.winfo_width(), 200)
        canvas_height = max(self.canvas.winfo_height(), 200)
        fit = min(canvas_width / width, canvas_height / height, 2.5)
        self._fit = fit
        scale = fit * self._zoom
        drawn_width = width * scale
        drawn_height = height * scale

        # When zoomed in, keep the image covering the canvas.
        limit_x = max(0.0, (drawn_width - canvas_width) / 2.0)
        limit_y = max(0.0, (drawn_height - canvas_height) / 2.0)
        pan_x = max(-limit_x, min(limit_x, self._pan[0]))
        pan_y = max(-limit_y, min(limit_y, self._pan[1]))
        self._pan = (pan_x, pan_y)
        origin_x = (canvas_width - drawn_width) / 2.0 + pan_x
        origin_y = (canvas_height - drawn_height) / 2.0 + pan_y

        left = max(0.0, -origin_x / scale)
        top = max(0.0, -origin_y / scale)
        right = min(float(width), (canvas_width - origin_x) / scale)
        bottom = min(float(height), (canvas_height - origin_y) / scale)
        self._view = (origin_x, origin_y, scale, scale)
        if right <= left or bottom <= top:
            return

        # Only the on-screen part is resampled, so zooming stays responsive.
        box = (
            int(math.floor(left)),
            int(math.floor(top)),
            int(math.ceil(right)),
            int(math.ceil(bottom)),
        )
        box = (box[0], box[1], max(box[0] + 1, box[2]), max(box[1] + 1, box[3]))
        patch = picture.crop(box)
        target_width = max(1, int(round(patch.width * scale)))
        target_height = max(1, int(round(patch.height * scale)))
        resample = Image.NEAREST if scale >= 1 else Image.LANCZOS
        if (target_width, target_height) != patch.size:
            patch = patch.resize((target_width, target_height), resample)

        self._photo = ImageTk.PhotoImage(patch)
        patch_x = origin_x + box[0] * scale
        patch_y = origin_y + box[1] * scale
        self.canvas.create_image(patch_x, patch_y, image=self._photo, anchor="nw")

        scale_x = patch.width / max(1, box[2] - box[0])
        scale_y = patch.height / max(1, box[3] - box[1])
        self._view = (patch_x - box[0] * scale_x, patch_y - box[1] * scale_y, scale_x, scale_y)

        if mode != "Mask" and subpaths:
            view_x, view_y, step_x, step_y = self._view
            segments = 10 if scale < 2.0 else 24
            for subpath in subpaths:
                points = _flatten(subpath, segments)
                if len(points) < 2:
                    continue
                coords: list[float] = []
                for x, y in points + [points[0]]:
                    coords.append(view_x + x * step_x)
                    coords.append(view_y + y * step_y)
                self.canvas.create_line(coords, fill=OUTLINE, width=1.0)

    def _on_resize(self, _event=None) -> None:
        if not self._ready:
            return
        if self._resize_job:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(120, self._render_cached)

    # -- colour picking --------------------------------------------------
    def start_picking(self) -> None:
        if self._base is None:
            messagebox.showinfo("No image yet", "Import an image first, then pick a colour from it.")
            return
        self._picking = True
        self.canvas.configure(cursor="crosshair")
        self.status_var.set("Click the preview to pick the colour you want to turn into a shape.")

    def _on_canvas_click(self, event: tk.Event) -> None:
        if not self._picking or self._base is None:
            return
        view_x, view_y, step_x, step_y = self._view
        x = int((event.x - view_x) / max(step_x, 1e-6))
        y = int((event.y - view_y) / max(step_y, 1e-6))
        if not (0 <= x < self._base.width and 0 <= y < self._base.height):
            return
        pixel = self._base.convert("RGB").getpixel((x, y))
        self._pick_colour = tuple(int(channel) for channel in pixel)
        self.swatch.configure(bg="#%02x%02x%02x" % self._pick_colour)
        self.target_var.set("Picked colour")
        self._picking = False
        self.canvas.configure(cursor="arrow")
        self.refresh_preview()

    # -- export ----------------------------------------------------------
    def export(self) -> None:
        if self.source is None:
            messagebox.showinfo("No image yet", "Import an image first.")
            return
        name = (self.name_var.get() or "Shape").strip()[:64]
        safe = re.sub(r'[<>:"/\\|?*]', "", name) or "Shape"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        target = filedialog.asksaveasfilename(
            title="Export custom shape",
            defaultextension=".csh",
            initialdir=str(OUTPUT_DIR),
            initialfile=f"{safe}.csh",
            filetypes=[("Photoshop custom shapes", "*.csh")],
        )
        if not target:
            return

        self.config(cursor="watch")
        self.status_var.set("Tracing at full resolution…")
        self.update_idletasks()
        try:
            opts = self.options(EXPORT_MAX_SIDE)
            image = tracer.prepare_image(self.source, EXPORT_MAX_SIDE)
            subpaths = tracer.trace_mask(tracer.build_mask(image, opts), opts)
            if not subpaths:
                raise RuntimeError(
                    "nothing was traced. Try another Target, or raise the Tolerance."
                )
            shape = csh.make_shape(name, subpaths)
            csh.write_csh(target, [shape])
            note = ""
            if self.svg_var.get():
                svg_path = csh.write_svg(Path(target).with_suffix(".svg"), shape)
                note = f"\nAlso wrote {svg_path.name}."
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            self.status_var.set("Export failed.")
            messagebox.showerror("Export failed", str(exc))
            return
        finally:
            self.config(cursor="")

        self.status_var.set(f"Exported {Path(target).name}")
        messagebox.showinfo(
            "Shape exported",
            f"{len(shape.subpaths)} contour(s), {shape.knot_count()} knots.{note}\n\n"
            f"{target}\n\n"
            "In Photoshop: Custom Shape tool → open the shape picker → gear menu → "
            "Load Shapes… and choose this file.",
        )

    def cancel(self) -> None:
        self.destroy()


def run() -> None:
    app = ShapeForge()
    app.mainloop()
