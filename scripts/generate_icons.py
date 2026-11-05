"""
generate_icons.py — Generates the 5mic v2.0 Industrial Pro-Audio App Icons (`icon.svg`, `icon.png`,
`icon.ico`) and GitHub README Hero Banner (`banner.png`).

Design Language:
- Teenage Engineering / Braun / Ableton inspired industrial monochrome + Signal Orange (`#FF5500`)
- Matte Carbon `#09090B` & Zinc `#18181B` precision grid enclosure
- Clean geometric waveform + splice-point crosshair (zero cheesy AI neon gradients or emojis)
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"


SVG_ICON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256">
  <!-- Matte Carbon Industrial Enclosure -->
  <rect x="8" y="8" width="240" height="240" rx="44" fill="#09090B" stroke="#27272A" stroke-width="6"/>
  <rect x="20" y="20" width="216" height="216" rx="34" fill="#121215" stroke="#18181B" stroke-width="2"/>
  <!-- Precision Waveform Bars (Zinc White) -->
  <rect x="44" y="114" width="12" height="28" rx="3" fill="#71717A"/>
  <rect x="66" y="86" width="12" height="84" rx="3" fill="#FAFAFA"/>
  <rect x="88" y="64" width="12" height="128" rx="3" fill="#FAFAFA"/>
  <rect x="110" y="96" width="12" height="64" rx="3" fill="#A1A1AA"/>
  <!-- Signal Orange Splice Cut Line (#FF5500) -->
  <line x1="133" y1="36" x2="133" y2="220" stroke="#FF5500" stroke-width="6" stroke-dasharray="10,6"/>
  <!-- Stitched Waveform Bars (Right of Cut) -->
  <rect x="144" y="74" width="12" height="108" rx="3" fill="#FF5500"/>
  <rect x="166" y="54" width="12" height="148" rx="3" fill="#FAFAFA"/>
  <rect x="188" y="92" width="12" height="72" rx="3" fill="#FAFAFA"/>
  <rect x="210" y="110" width="12" height="36" rx="3" fill="#71717A"/>
  <!-- Top-Left Technical Index Mark -->
  <circle cx="46" cy="46" r="8" fill="#22C55E"/>
  <text x="64" y="53" font-family="DejaVu Sans Mono, monospace" font-weight="700" font-size="20" fill="#A1A1AA">5M</text>
</svg>
"""


def draw_icon_image(size: int = 256) -> Image.Image:
    scale = 2
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    pad = int(s * 0.035)
    radius = int(s * 0.17)
    d.rounded_rectangle(
        [pad, pad, s - pad, s - pad],
        radius=radius,
        fill=(9, 9, 11, 255),
        outline=(39, 39, 42, 255),
        width=int(s * 0.024),
    )

    in_pad = int(s * 0.08)
    d.rounded_rectangle(
        [in_pad, in_pad, s - in_pad, s - in_pad],
        radius=int(radius * 0.78),
        fill=(18, 18, 21, 255),
        outline=(27, 27, 31, 255),
        width=max(2, int(s * 0.008)),
    )

    # Geometric Waveform Bars with Signal Orange Splice Seam
    bars = [
        (0.17, 0.44, 0.56, (113, 113, 122, 255)),
        (0.26, 0.33, 0.67, (250, 250, 250, 255)),
        (0.35, 0.25, 0.75, (250, 250, 250, 255)),
        (0.44, 0.38, 0.62, (161, 161, 170, 255)),
        # Splice seam at 0.525
        (0.57, 0.29, 0.71, (255, 85, 0, 255)),
        (0.66, 0.21, 0.79, (250, 250, 250, 255)),
        (0.75, 0.36, 0.64, (250, 250, 250, 255)),
        (0.84, 0.43, 0.57, (113, 113, 122, 255)),
    ]
    bw = int(s * 0.046)
    for x_rel, y0_rel, y1_rel, col in bars:
        x0 = int(s * x_rel)
        y0 = int(s * y0_rel)
        y1 = int(s * y1_rel)
        d.rounded_rectangle([x0, y0, x0 + bw, y1], radius=int(s * 0.012), fill=col)

    # Vertical dashed splice line at x = 0.525
    seam_x = int(s * 0.525)
    dash_h = int(s * 0.035)
    gap_h = int(s * 0.022)
    for y_cur in range(int(s * 0.14), int(s * 0.86), dash_h + gap_h):
        d.line(
            [(seam_x, y_cur), (seam_x, min(int(s * 0.86), y_cur + dash_h))],
            fill=(255, 85, 0, 255),
            width=int(s * 0.022),
        )

    # Top-left status indicator dot + "5M" technical label
    dot_x, dot_y, dot_r = int(s * 0.18), int(s * 0.18), int(s * 0.028)
    d.ellipse([dot_x - dot_r, dot_y - dot_r, dot_x + dot_r, dot_y + dot_r], fill=(34, 197, 94, 255))
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", int(s * 0.075)
        )
    except Exception:
        font = ImageFont.load_default()
    d.text((int(s * 0.24), int(s * 0.14)), "5M", fill=(161, 161, 170, 255), font=font)

    return img.resize((size, size), Image.Resampling.LANCZOS)


def draw_readme_banner() -> Image.Image:
    """Render an industrial systems-engineering 1200x360 GitHub header banner."""
    w, h = 1200, 360
    img = Image.new("RGBA", (w, h), (9, 9, 11, 255))
    d = ImageDraw.Draw(img)

    # Subtle 24px technical dot matrix grid
    for gx in range(24, w, 24):
        for gy in range(24, h, 24):
            d.point((gx, gy), fill=(39, 39, 42, 255))

    d.rounded_rectangle(
        [16, 16, w - 16, h - 16],
        radius=16,
        outline=(39, 39, 42, 255),
        width=2,
    )

    icon_img = draw_icon_image(164)
    img.paste(icon_img, (52, 48), icon_img)

    try:
        f_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 46)
        f_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
        f_mono = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 13)
        f_mono_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 13)
    except Exception:
        f_title = f_sub = f_mono = f_mono_b = ImageFont.load_default()

    d.text((248, 52), "5mic", fill=(250, 250, 250, 255), font=f_title)
    d.rounded_rectangle([380, 62, 446, 90], radius=6, fill=(255, 85, 0, 255))
    d.text((392, 68), "v2.0", fill=(9, 9, 11, 255), font=f_mono_b)

    d.text(
        (248, 112),
        "Real-Time Coarticulation Slicer & Concatenative Voice Engine",
        fill=(228, 228, 231, 255),
        font=f_sub,
    )
    d.text(
        (248, 148),
        "12 kHz 8-Bit u-Law Arena  //  Phase-Aligned Hann Crossfade  //  Single-Command TUI + Overlay",
        fill=(113, 113, 122, 255),
        font=f_mono,
    )

    specs = [
        ("LATENCY", "< 28 ms"),
        ("MEMORY", "< 145 MB"),
        ("STT HUB", "Vosk + Faster-Whisper"),
        ("PLATFORMS", "Linux PipeWire / Win WASAPI"),
    ]
    sx = 248
    for label, val in specs:
        text = f"{label}: {val}"
        bbox = d.textbbox((0, 0), text, font=f_mono_b)
        bw = (bbox[2] - bbox[0]) + 24
        d.rounded_rectangle(
            [sx, 182, sx + bw, 214],
            radius=6,
            fill=(18, 18, 21, 255),
            outline=(39, 39, 42, 255),
            width=1,
        )
        d.text((sx + 12, 190), text, fill=(212, 212, 216, 255), font=f_mono_b)
        sx += bw + 10

    # Industrial Floating Mini-Window Preview at bottom
    px0, py0, px1, py1 = 52, 240, 1148, 320
    d.rounded_rectangle(
        [px0, py0, px1, py1],
        radius=24,
        fill=(18, 18, 21, 255),
        outline=(63, 63, 70, 255),
        width=2,
    )
    # REC badge
    d.rounded_rectangle(
        [px0 + 16, py0 + 14, px0 + 84, py0 + 42],
        radius=10,
        fill=(24, 24, 27, 255),
        outline=(34, 197, 94, 255),
        width=1,
    )
    d.ellipse([px0 + 26, py0 + 24, px0 + 34, py0 + 32], fill=(34, 197, 94, 255))
    d.text((px0 + 42, py0 + 21), "REC", fill=(250, 250, 250, 255), font=f_mono_b)

    d.text(
        (px0 + 102, py0 + 20),
        "5mic > a couple big businesses called tesla|",
        fill=(250, 250, 250, 255),
        font=f_mono_b,
    )
    d.text(
        (px0 + 102, py0 + 50),
        'LIVE: 27 clips (1W: 19)  |  HEAR SELF: ON  |  ["a couple" 134Hz] + ["big businesses" 128Hz] + ["called tesla" 142Hz] (14.2ms)',
        fill=(113, 113, 122, 255),
        font=f_mono,
    )

    # Right control pills inside preview
    d.rounded_rectangle([px1 - 210, py0 + 14, px1 - 140, py0 + 42], radius=8, fill=(24, 24, 27, 255), outline=(63, 63, 70, 255))
    d.text((px1 - 194, py0 + 21), "CHAOS", fill=(250, 250, 250, 255), font=f_mono_b)

    d.rounded_rectangle([px1 - 132, py0 + 14, px1 - 62, py0 + 42], radius=8, fill=(24, 24, 27, 255), outline=(255, 85, 0, 255))
    d.text((px1 - 118, py0 + 21), "RADIO", fill=(255, 85, 0, 255), font=f_mono_b)

    d.rounded_rectangle([px1 - 54, py0 + 14, px1 - 16, py0 + 42], radius=8, fill=(39, 39, 42, 255), outline=(255, 85, 0, 255))
    d.text((px1 - 46, py0 + 21), "PIN", fill=(250, 250, 250, 255), font=f_mono_b)

    return img


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "icon.svg").write_text(SVG_ICON, encoding="utf-8")

    icon_256 = draw_icon_image(256)
    icon_256.save(ASSETS / "icon.png", format="PNG")
    icon_256.save(
        ASSETS / "icon.ico",
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )

    banner = draw_readme_banner()
    banner.save(ASSETS / "banner.png", format="PNG")
    print("Generated industrial v2.0 assets/icon.svg, assets/icon.png, assets/icon.ico, and assets/banner.png")


if __name__ == "__main__":
    main()
