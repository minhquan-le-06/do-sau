"""Zero-dependency visualization helpers (PIL image grids + crisp SVG charts) for phong-3d notebooks.

Works out-of-the-box in JupyterLab, VS Code, Colab, and offline environments without requiring matplotlib.
"""
from __future__ import annotations

import base64
import html
import io
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw


class _RichOutput:
    """Minimal IPython-compatible rich display wrapper (PNG or SVG)."""

    def __init__(self, mime: str, data: str):
        self._mime = mime
        self._data = data

    def _repr_mimebundle_(self, include=None, exclude=None):
        return {self._mime: self._data}

    def _repr_svg_(self):
        return self._data if self._mime == "image/svg+xml" else None

    def _repr_png_(self):
        return base64.b64decode(self._data) if self._mime == "image/png" else None


def display_rich(obj):
    """Display rich object in IPython/Jupyter or register it for the offline nbformat runner."""
    try:
        from IPython.display import display
        display(obj)
        return
    except ImportError:
        pass
    hook = globals().get("_CAPTURE_HOOK")
    if callable(hook):
        hook(obj)


def colorize(arr: np.ndarray, cmap: int = cv2.COLORMAP_INFERNO, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    """Map a 2D float array to an RGB uint8 image."""
    a = np.nan_to_num(arr.astype(np.float32))
    lo = float(a.min()) if vmin is None else float(vmin)
    hi = float(a.max()) if vmax is None else float(vmax)
    norm = np.clip((a - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    bgr = cv2.applyColorMap(np.round(norm * 255).astype(np.uint8), cmap)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def show_grid(panels: list[tuple[str, np.ndarray | Image.Image]], cols: int = 3, thumb_w: int = 280) -> _RichOutput:
    """Compose labeled RGB panels into a compact PNG grid for notebook display."""
    tiles = []
    for title, img in panels:
        if isinstance(img, Image.Image):
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        else:
            rgb = np.asarray(img)
            if rgb.ndim == 2:
                rgb = colorize(rgb)
            elif rgb.dtype != np.uint8:
                rgb = np.clip(rgb * (255.0 if rgb.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        h, w = rgb.shape[:2]
        tw = thumb_w
        th = max(32, round(h * tw / max(w, 1)))
        resized = Image.fromarray(rgb).resize((tw, th), Image.Resampling.LANCZOS)
        tiles.append((title, resized))

    rows = math.ceil(len(tiles) / cols)
    pad = 8
    header = 22
    cell_h = max(im.height for _, im in tiles) + header
    canvas = Image.new("RGB", (cols * thumb_w + (cols + 1) * pad, rows * cell_h + (rows + 1) * pad), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    for idx, (title, im) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x = pad + c * (thumb_w + pad)
        y = pad + r * (cell_h + pad)
        draw.text((x + 2, y + 4), title[:42], fill=(20, 24, 31))
        canvas.paste(im, (x, y + header))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    out = _RichOutput("image/png", base64.b64encode(buf.getvalue()).decode("ascii"))
    display_rich(out)
    return out


def svg_bar_chart(
    title: str,
    labels: list[str],
    values: list[float],
    unit: str = "",
    color: str = "#2563eb",
    width: int = 620,
    height: int = 240,
) -> _RichOutput:
    """Render a crisp horizontal SVG bar chart."""
    vmax = max(max(values) if values else 1.0, 1e-6)
    left, right, top, bottom = 185, 65, 36, 16
    row_h = max(24, (height - top - bottom) // max(len(labels), 1))
    total_h = top + bottom + row_h * len(labels)
    plot_w = width - left - right
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{total_h}" style="background:#fff;border:1px solid #e2e8f0;border-radius:6px;font-family:system-ui,sans-serif">',
        f'<text x="{left}" y="22" font-size="13" font-weight="600" fill="#0f172a">{html.escape(title)}</text>',
    ]
    for i, (lab, val) in enumerate(zip(labels, values)):
        y = top + i * row_h
        bw = max(2.0, (val / vmax) * plot_w)
        parts.append(f'<text x="{left - 8}" y="{y + row_h * 0.62:.1f}" text-anchor="end" font-size="11" fill="#334155">{html.escape(lab)}</text>')
        parts.append(f'<rect x="{left}" y="{y + 4}" width="{bw:.1f}" height="{row_h - 10}" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{left + bw + 6:.1f}" y="{y + row_h * 0.62:.1f}" font-size="11" fill="#0f172a">{val:.2f}{html.escape(unit)}</text>')
    parts.append("</svg>")
    out = _RichOutput("image/svg+xml", "".join(parts))
    display_rich(out)
    return out


def svg_scatter_pareto(
    title: str,
    xlabel: str,
    ylabel: str,
    points: list[tuple[str, float, float, str]],
    width: int = 620,
    height: int = 280,
) -> _RichOutput:
    """Render a crisp SVG Pareto scatter plot: points = [(label, x, y, color)]."""
    left, right, top, bottom = 68, 30, 36, 44
    plot_w, plot_h = width - left - right, height - top - bottom
    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    xpad = max((xmax - xmin) * 0.12, 1e-3)
    ypad = max((ymax - ymin) * 0.15, 1e-3)
    xmin, xmax = xmin - xpad, xmax + xpad
    ymin, ymax = ymin - ypad, ymax + ypad

    def sx(v):
        return left + (v - xmin) / (xmax - xmin) * plot_w

    def sy(v):
        return top + plot_h - (v - ymin) / (ymax - ymin) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" style="background:#fff;border:1px solid #e2e8f0;border-radius:6px;font-family:system-ui,sans-serif">',
        f'<text x="{width/2:.0f}" y="22" text-anchor="middle" font-size="13" font-weight="600" fill="#0f172a">{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#94a3b8"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#94a3b8"/>',
        f'<text x="{left+plot_w/2:.0f}" y="{height-10}" text-anchor="middle" font-size="11" fill="#475569">{html.escape(xlabel)}</text>',
        f'<text x="16" y="{top+plot_h/2:.0f}" text-anchor="middle" font-size="11" fill="#475569" transform="rotate(-90 16 {top+plot_h/2:.0f})">{html.escape(ylabel)}</text>',
    ]
    for lab, xv, yv, col in points:
        cx, cy = sx(xv), sy(yv)
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{col}" stroke="#fff" stroke-width="1.5"/>')
        parts.append(f'<text x="{cx + 8:.1f}" y="{cy + 4:.1f}" font-size="10.5" fill="#0f172a">{html.escape(lab)}</text>')
    parts.append("</svg>")
    out = _RichOutput("image/svg+xml", "".join(parts))
    display_rich(out)
    return out
