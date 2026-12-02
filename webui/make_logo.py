"""Draw the app logo (terracotta disc + cream line-art house, matching ui.ICONS["home"]) as webui/logo.png.

Used as the browser-tab icon. Run:  py webui/make_logo.py
"""
from pathlib import Path

from PIL import Image, ImageDraw

S = 512                      # draw large, then downsample for smooth edges
GREEN, INK = (180, 83, 42, 255), (255, 250, 242, 255)
OUT = Path(__file__).resolve().with_name("logo.png")


def p(x, y):
    """Map the 24px icon grid onto the canvas, leaving a margin inside the disc."""
    pad, scale = S * 0.2, S * 0.6 / 24
    return (pad + x * scale, pad + y * scale)


img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.ellipse((0, 0, S - 1, S - 1), fill=GREEN)
w = int(S * 0.05)
d.line([p(3, 10), p(12, 3), p(21, 10), p(21, 21), p(3, 21), p(3, 10)], fill=INK, width=w, joint="curve")
d.line([p(9, 21), p(9, 14), p(15, 14), p(15, 21)], fill=INK, width=w, joint="curve")
img.resize((128, 128), Image.LANCZOS).save(OUT)
print("wrote", OUT)
