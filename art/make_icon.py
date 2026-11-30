"""Dessine l'icône BestBirdPics (mêmes formes que bestbirdpics.svg) en PNG et ICO."""
from PIL import Image, ImageDraw
S = 1024; k = S / 56
def P(pts): return [(x * k, y * k) for x, y in pts]
def bez(p0, p1, p2, p3, n=32):
    out = []
    for i in range(n + 1):
        t = i / n; a, b, c, e = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t ** 3
        out.append((a * p0[0] + b * p1[0] + c * p2[0] + e * p3[0], a * p0[1] + b * p1[1] + c * p2[1] + e * p3[1]))
    return out
im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
d.rounded_rectangle([0, 0, S - 1, S - 1], radius=14 * k, fill="#2f6f3e")
pts = ([(8, 40)] + bez((8, 40), (14, 39), (18, 37), (21, 33)) + bez((21, 33), (23, 28), (26, 24), (32, 24))
       + bez((32, 24), (35, 24), (37, 25), (38, 27)) + [(44, 28), (39, 31)]
       + bez((39, 31), (38, 38), (32, 43), (23, 43)) + bez((23, 43), (18, 43), (13, 42), (8, 40)))
d.polygon(P(pts), fill="white"); d.polygon(P([(8, 40), (5, 45), (14, 42)]), fill="white")
d.ellipse(P([(33.9, 26.4), (37.1, 29.6)]), fill="#2f6f3e")
d.line(P([(14, 46), (44, 46)]), fill="#a5d6a7", width=int(2.5 * k))
for x in (14, 44): d.ellipse(P([(x - 1.25, 44.75), (x + 1.25, 47.25)]), fill="#a5d6a7")
d.polygon(P([(43, 7), (45.1, 11.6), (50.1, 12.2), (46.4, 15.6), (47.4, 20.5), (43, 18), (38.6, 20.5), (39.6, 15.6), (35.9, 12.2), (40.9, 11.6)]), fill="#ffd54f")
im = im.resize((256, 256), Image.LANCZOS)
im.save("art/bestbirdpics.png")
im.save("bestbirdpics.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
