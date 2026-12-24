"""Render a caller-designed graphic with the pinned TAC image tooling."""
from io import BytesIO
import json
from pathlib import Path
import re
import sys

from PIL import Image, ImageDraw, ImageFont


FONTS = Path("/tmp/tac-smoke.cLUdTb/chroot/bundle/rootfs/usr/share/fonts/truetype/dejavu")
FAMILIES = {"sans": "DejaVuSans-Bold.ttf", "serif": "DejaVuSerif-Bold.ttf", "mono": "DejaVuSansMono-Bold.ttf"}


def color(value):
    if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise ValueError("Supply a six-digit hex color.")
    return value


def render(background, layers):
    if not isinstance(layers, list) or not 1 <= len(layers) <= 32:
        raise ValueError("Supply 1–32 drawing layers in paint order.")
    scale = 3
    image = Image.new("RGB", (256*scale, 256*scale), color(background))
    draw = ImageDraw.Draw(image)
    for layer in layers:
        shape = layer["shape"]
        fill = color(layer["color"])
        coords = layer["coordinates"]
        if not isinstance(coords, list) or any(type(v) is not int or not 0 <= v <= 255 for v in coords):
            raise ValueError("Use integer coordinates from 0 to 255.")
        xy = [v*scale for v in coords]
        if shape == "text" and len(xy) == 2:
            text = layer.get("text", "")
            size = layer.get("font_size", 64)
            if not isinstance(text,str) or not 1 <= len(text) <= 40 or type(size) is not int or not 8 <= size <= 245:
                raise ValueError("Use 1–40 characters and a font size from 8 to 245.")
            font = ImageFont.truetype(str(FONTS / FAMILIES[layer.get("font","sans")]), size*scale)
            box = draw.textbbox((0,0), text, font=font)
            centered = (xy[0]-(box[0]+box[2])/2, xy[1]-(box[1]+box[3])/2)
            draw.text(centered, text, fill=fill, font=font)
        elif shape in {"rectangle","ellipse"} and len(xy) == 4 and xy[0] <= xy[2] and xy[1] <= xy[3]:
            getattr(draw,shape)(xy, fill=fill)
        elif shape == "polygon" and len(xy)%2 == 0 and 6 <= len(xy) <= 64:
            draw.polygon(xy, fill=fill)
        else:
            raise ValueError("Invalid shape or coordinates.")
    out = BytesIO()
    image.resize((256,256), Image.Resampling.LANCZOS).save(out, format="PNG", optimize=True)
    return out.getvalue()


if __name__ == "__main__":
    sys.stdout.buffer.write(render(**json.load(sys.stdin)))

