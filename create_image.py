import os, platform
import numpy as np
import cv2
from PIL import Image, ImageFont, ImageDraw

# DENSITY OPTIONS
DENSITY_MAP = {
    "1": "@%#*+=-:. ", 
    "2": "MWNXK0Okxdolc:;,. ", 
    "3": [chr(i) for i in range(32, 127)] 
}

def load_monospace_font(size=20):
    system = platform.system()
    mac = ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Monaco.ttf"]
    win = [r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\cour.ttf"]
    linux = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]

    search = mac if system == "Darwin" else win if system == "Windows" else linux
    for p in search:
        if os.path.exists(p):
            try: return ImageFont.truetype(p, size)
            except: pass
    return ImageFont.load_default()

font = load_monospace_font(20)

def get_font_cell(font):
    # Deliberately tight: only as tall as "M". Rows pack closely together, which
    # gives the solid, high-contrast look (tails of g, y, _ get cut off).
    bbox = font.getbbox("M")
    return (int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1]))

CELL = get_font_cell(font)

def glyph_bitmap(ch, font, cell):
    w, h = cell
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    d.text((0, 0), ch, font=font, fill=255)
    return np.array(im, dtype=np.float32) / 255.0

def match_glyphs(patches, glyphs):
    """Index of the closest glyph (L1 distance) for each patch. Both are (count, pixels)."""
    return np.abs(patches[:, None, :] - glyphs[None, :, :]).sum(axis=2).argmin(axis=1)

def enhance_contrast(gray, gamma_val=1.2):
    # FIXED: Argument is tileGridSize
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    g = clahe.apply((gray * 255).astype(np.uint8)) / 255.0
    return np.clip(np.power(g, gamma_val), 0, 1)

# Colour strength of the characters
COLOR_GAMMA = 0.7       # lower = brighter, 1.0 = no change
COLOR_SATURATION = 1.3  # higher = more vivid, 1.0 = no change

def boost(c):
    # Work relative to the strongest channel so brightening doesn't wash colours out
    peak = max(c)
    if peak <= 0:
        return (0, 0, 0)
    scale = (peak / 255) ** (COLOR_GAMMA - 1)
    return tuple(min(255, max(0, int((peak - (peak - v) * COLOR_SATURATION) * scale))) for v in c)

def load_image(path):
    # cv2.imread can't open non-ASCII paths on Windows, so read the bytes ourselves
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None

def ask_number(prompt, default, cast):
    while True:
        try:
            value = cast(input(prompt).strip() or default)
            if 0 < value < float("inf"):
                return value
        except ValueError:
            pass
        print("Please enter a number greater than 0.")

def image_to_ascii_dynamic():
    # --- USER OPTIONS ---
    path_input = input("Enter image path: ").strip()
    # Handle quotes if user dragged and dropped the file
    img_path = path_input.strip("\"'")

    if not os.path.isfile(img_path):
        print(f"File not found: {img_path}"); return

    print("\nSelect Density:\n1: Simple (@%#*+=-:.)\n2: Medium (Balanced)\n3: Full (Standard ASCII)")
    d_choice = input("Choice [1-3]: ").strip()
    charset = DENSITY_MAP.get(d_choice, DENSITY_MAP["2"])

    is_grayscale = input("Enable Grayscale output? (y/n): ").strip().lower() == 'y'
    cols = ask_number("Width in characters (default 160): ", 160, int)
    gamma = ask_number("Gamma (default 1.2, higher = darker shadows): ", 1.2, float)

    # Precompute glyphs
    glyphs = np.array([glyph_bitmap(ch, font, CELL).ravel() for ch in charset])

    # Process Image
    img = load_image(img_path)
    if img is None:
        print("Error: Could not decode image."); return

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    cw, ch = CELL
    rows = max(1, int(cols * (h/w) * (cw/ch)))
    target_px = (cols*cw, rows*ch)
    img_small = cv2.resize(img, target_px, interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img_small, cv2.COLOR_RGB2GRAY) / 255.0
    gray = enhance_contrast(gray, gamma)

    out = Image.new("RGB", target_px, (0,0,0))
    draw = ImageDraw.Draw(out)

    print(f"Generating {cols}x{rows} ASCII art...")

    for r in range(rows):
        # Split this row of the image into one flattened patch per character
        strip = gray[r*ch:(r+1)*ch]
        patches = strip.reshape(ch, cols, cw).swapaxes(0, 1).reshape(cols, ch*cw)
        best = match_glyphs(patches, glyphs)
        for c in range(cols):
            x0, y0 = c*cw, r*ch
            best_char = charset[best[c]]

            # Color handling
            color_sample = img_small[y0:y0+ch, x0:x0+cw].mean(axis=(0,1))
            if is_grayscale:
                avg = int(sum(color_sample)/3)
                color = (avg, avg, avg)
            else:
                color = tuple(int(v) for v in color_sample)
            color = boost(color)

            draw.text((x0, y0), best_char, font=font, fill=color)

    out_name = "output_ascii.png"
    out.save(out_name)
    print(f"Done! Saved to: {os.path.abspath(out_name)}")

if __name__ == "__main__":
    image_to_ascii_dynamic()