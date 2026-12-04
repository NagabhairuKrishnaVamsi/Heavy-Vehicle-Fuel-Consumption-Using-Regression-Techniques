
import os
from PIL import Image, ImageDraw

S = 2                      # supersampling for smooth edges
W, H = 640 * S, 360 * S
OUT = "assets/vehicles"
os.makedirs(OUT, exist_ok=True)

ROAD_Y = int(H * 0.80)
DARK = (34, 38, 46)
GLASS = (176, 214, 240)
TYRE = (30, 30, 34)
RIM = (190, 192, 198)

SCHEMES = {
    "Light Truck":  ((42, 120, 214), (235, 238, 242)),
    "Medium Truck": ((235, 104, 52), (240, 240, 236)),
    "Heavy Truck":  ((27, 150, 110), (226, 230, 234)),
    "Trailer":      ((98, 80, 214), (232, 234, 238)),
    "Bus":          ((237, 161, 0), (255, 255, 255)),
    "Tanker":       ((227, 73, 72), (205, 210, 216)),
    "Dump Truck":   ((201, 133, 0), (110, 104, 96)),
}


def s(*v):
    return [int(x * S) for x in v]


def background(d):
    for y in range(H):
        t = y / H
        c = (int(222 - 40 * t), int(236 - 30 * t), int(250 - 20 * t))
        d.line([(0, y), (W, y)], fill=c)
    # distant hills
    d.ellipse([-200 * S, ROAD_Y - 120 * S, 300 * S, ROAD_Y + 140 * S], fill=(196, 218, 200))
    d.ellipse([200 * S, ROAD_Y - 90 * S, 820 * S, ROAD_Y + 160 * S], fill=(180, 208, 188))
    d.rectangle([0, ROAD_Y, W, H], fill=(70, 74, 82))
    for x in range(0, W, 80 * S):
        d.rectangle([x, ROAD_Y + 30 * S, x + 44 * S, ROAD_Y + 36 * S], fill=(236, 236, 230))


def wheel(d, cx, r=24):
    cy = ROAD_Y // S - r + 4
    d.ellipse(s(cx - r, cy - r, cx + r, cy + r), fill=TYRE)
    d.ellipse(s(cx - r * .55, cy - r * .55, cx + r * .55, cy + r * .55), fill=RIM)
    d.ellipse(s(cx - r * .18, cy - r * .18, cx + r * .18, cy + r * .18), fill=DARK)


def cab(d, x, w, h, color, r=18):
    """Cab facing right with windscreen at the front (x + w)."""
    base = ROAD_Y // S - 20
    d.rounded_rectangle(s(x, base - h, x + w, base), radius=r * S, fill=color)
    d.rounded_rectangle(s(x + w * .45, base - h + 10, x + w - 8, base - h * .48), radius=8 * S, fill=GLASS)
    d.rectangle(s(x + w - 6, base - 22, x + w + 4, base - 10), fill=(255, 220, 120))   # headlight
    d.rectangle(s(x, base - 8, x + w + 6, base), fill=DARK)                           # bumper / chassis
    return base


def chassis(d, x1, x2):
    base = ROAD_Y // S - 20
    d.rectangle(s(x1, base - 10, x2, base), fill=DARK)


def light_truck(d, c, b):
    chassis(d, 150, 470)
    d.rounded_rectangle(s(150, 140, 380, 252), radius=8 * S, fill=b, outline=(150, 154, 160), width=2 * S)
    cab(d, 385, 105, 120, c)
    wheel(d, 200, 26), wheel(d, 440, 26)


def medium_truck(d, c, b):
    chassis(d, 90, 500)
    d.rounded_rectangle(s(90, 100, 390, 252), radius=8 * S, fill=b, outline=(150, 154, 160), width=2 * S)
    d.rectangle(s(90, 140, 390, 150), fill=c)
    cab(d, 395, 120, 140, c)
    wheel(d, 150, 28), wheel(d, 210, 28), wheel(d, 460, 28)


def heavy_truck(d, c, b):
    chassis(d, 50, 540)
    d.rounded_rectangle(s(50, 90, 400, 252), radius=6 * S, fill=b, outline=(150, 154, 160), width=2 * S)
    for x in range(70, 400, 40):
        d.line(s(x, 100, x, 242), fill=(200, 204, 210), width=2 * S)
    cab(d, 405, 135, 165, c)
    d.rectangle(s(420, 115, 432, 160), fill=DARK)    # exhaust stack
    wheel(d, 100, 30), wheel(d, 168, 30), wheel(d, 490, 30)


def trailer(d, c, b):
    chassis(d, 20, 600)
    d.rounded_rectangle(s(20, 90, 450, 252), radius=6 * S, fill=b, outline=(150, 154, 160), width=2 * S)
    d.rectangle(s(20, 222, 450, 232), fill=c)
    cab(d, 462, 125, 170, c)
    d.rectangle(s(476, 108, 488, 150), fill=DARK)
    for x in (60, 120, 180):
        wheel(d, x, 28)
    wheel(d, 470, 28), wheel(d, 550, 28)


def bus(d, c, b):
    base = ROAD_Y // S - 20
    d.rounded_rectangle(s(40, 110, 600, base), radius=22 * S, fill=c)
    d.rectangle(s(40, 240, 600, 256), fill=b)
    for x in range(60, 520, 70):
        d.rounded_rectangle(s(x, 135, x + 58, 205), radius=6 * S, fill=GLASS)
    d.rounded_rectangle(s(530, 130, 594, 230), radius=10 * S, fill=GLASS)   # windscreen
    d.rectangle(s(470, 210, 515, base - 6), fill=(60, 66, 76))              # door
    d.rectangle(s(586, base - 30, 600, base - 18), fill=(255, 220, 120))
    wheel(d, 130, 30), wheel(d, 480, 30)


def tanker(d, c, b):
    chassis(d, 30, 560)
    d.rounded_rectangle(s(30, 120, 420, 252), radius=66 * S, fill=b, outline=(140, 146, 154), width=3 * S)
    d.rectangle(s(30, 180, 420, 194), fill=c)
    for x in (120, 240, 340):
        d.rectangle(s(x, 108, x + 34, 122), fill=(140, 146, 154))
    cab(d, 430, 130, 165, c)
    wheel(d, 80, 28), wheel(d, 140, 28), wheel(d, 200, 28), wheel(d, 480, 28)


def dump_truck(d, c, b):
    chassis(d, 60, 540)
    d.polygon(s(60, 140, 400, 150, 385, 252, 80, 252), fill=b)
    d.polygon(s(60, 140, 400, 150, 400, 162, 60, 152), fill=c)
    # gravel heap
    d.chord(s(90, 105, 380, 205), 180, 360, fill=(150, 128, 98))
    cab(d, 410, 130, 160, c)
    wheel(d, 120, 32), wheel(d, 195, 32), wheel(d, 480, 32)


DRAW = {
    "Light Truck": light_truck, "Medium Truck": medium_truck, "Heavy Truck": heavy_truck,
    "Trailer": trailer, "Bus": bus, "Tanker": tanker, "Dump Truck": dump_truck,
}

if __name__ == "__main__":
    for name, fn in DRAW.items():
        img = Image.new("RGB", (W, H))
        d = ImageDraw.Draw(img)
        background(d)
        fn(d, *SCHEMES[name])
        img = img.resize((W // S, H // S), Image.LANCZOS)
        path = os.path.join(OUT, name.lower().replace(" ", "_") + ".png")
        img.save(path)
        print("saved", path)
