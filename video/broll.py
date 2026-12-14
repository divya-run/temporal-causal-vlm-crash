"""Cutaway scenes and the name card for the on-camera demo video (pink deck style).

    python video/broll.py          # writes video/broll/*.mp4 and video/broll/lower_third.png

Every number shown comes from results/final_numbers.json (via t23.report).
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("T23_VIDEO_OUT", "video/scenes")
import make_video as mv  # noqa: E402  (clip loading + text helpers)

W, H, FPS = 1920, 1080, 30
OUT = "video/broll"
os.makedirs(OUT, exist_ok=True)
N = json.load(open("results/final_numbers.json"))

PAPER = (255, 244, 246)
PAPER2 = (251, 227, 234)
PLUM = (59, 33, 64)
INK = (58, 36, 56)
INK2 = (122, 95, 116)
ROSE = (194, 65, 127)
ROSE_L = (255, 179, 214)
CORAL = (232, 115, 90)
LILAC = (167, 122, 181)
MINT = (36, 97, 63)
F = mv.F
DISP = lambda s: ImageFont.truetype(F + "InterDisplay-Bold.otf", s)
SEMI, REG, BOLD = mv.SEMI, mv.REG, mv.BOLD
appear, text, para = mv.appear, mv.text, mv.para


def grad_bg(c1, c2):
    a = np.linspace(0, 1, W)[None, :, None]
    b = np.linspace(0, 1, H)[:, None, None]
    t = (a * 0.6 + b * 0.4)
    arr = (np.array(c1)[None, None, :] * (1 - t) + np.array(c2)[None, None, :] * t).astype(np.uint8)
    return Image.fromarray(np.broadcast_to(arr, (H, W, 3)).copy())


BG_LIGHT = grad_bg((255, 244, 246), (236, 226, 250))
BG_DARK = grad_bg((59, 33, 64), (90, 45, 94))


def rounded_paste(img, im, xy, r=28):
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, im.size[0], im.size[1]], r, fill=255)
    img.paste(im, xy, mask)


def b1_reveal(t):  # 12 s
    img = BG_LIGHT.copy()
    d = ImageDraw.Draw(img)
    k = int((t * 10) % len(mv.CLIP2))
    rounded_paste(img, mv.CLIP2[k].resize((860, 484)), (110, 260))
    text(d, (110, 110), "Qwen2.5-VL-3B · “How many cars passed before the crash?”", SEMI(40), INK, alpha=appear(t, 0), bg=PAPER)
    text(d, (110, 170), "Correct answer: B", BOLD(44), ROSE, alpha=appear(t, 0.3), bg=PAPER)
    rows = [("Frames in order", ROSE), ("Shuffled", ROSE), ("Played backwards", ROSE), ("No video at all", CORAL)]
    for i, (lab, col) in enumerate(rows):
        a = appear(t, 1.5 + 2.0 * i, 0.5)
        y = 270 + i * 118
        if a <= 0:
            continue
        d.rounded_rectangle([1040, y, 1810, y + 96], 48, fill=(255, 255, 255), outline=(251, 227, 234), width=3)
        text(d, (1090, y + 26), lab, SEMI(42), INK, alpha=a, bg=(255, 255, 255))
        text(d, (1760, y + 18), "B ✓", BOLD(52), col, anchor="ra", alpha=a, bg=(255, 255, 255))
    a = appear(t, 9.6)
    text(d, (W / 2, 900), "Right every time — even with its eyes closed.", BOLD(56), PLUM, anchor="ma", alpha=a, bg=PAPER2)
    return img


def b2_probes(t):  # 12 s
    img = BG_LIGHT.copy()
    d = ImageDraw.Draw(img)
    text(d, (130, 100), "Scramble it or remove it — the answers barely move", DISP(64), INK, alpha=appear(t, 0), bg=PAPER)
    text(d, (130, 190), "Temporal questions, accuracy (%), 60 questions per bar", REG(36), INK2, alpha=appear(t, 0.3), bg=PAPER)
    conds = [("orig4", "In order"), ("shuffle4", "Shuffled"), ("reverse4", "Backwards"), ("single1", "One frame"), ("blind", "No video")]
    for mi, model in enumerate(["3B", "7B"]):
        x0 = 130 + mi * 860
        text(d, (x0, 290), f"Qwen2.5-VL-{model}", BOLD(44), ROSE, alpha=appear(t, 0.5), bg=PAPER)
        for i, (c, lab) in enumerate(conds):
            k = N["probe"][model][c]["temporal"] if c != "blind" else N["acc"][model]["temporal"]["blind"]
            v = 100 * k / 60
            a = appear(t, 1.2 + 0.35 * i + 0.4 * mi, 0.9)
            y = 380 + i * 112
            text(d, (x0, y + 14), lab, SEMI(36), INK, alpha=appear(t, 0.8), bg=PAPER)
            bw = int(440 * v / 100 * a)
            col = CORAL if c == "blind" else ROSE if c == "orig4" else LILAC
            d.rounded_rectangle([x0 + 250, y, x0 + 250 + max(bw, 30), y + 70], 35, fill=col)
            if a > 0.95:
                text(d, (x0 + 250 + bw + 18, y + 12), f"{v:.0f}", BOLD(40), INK, bg=PAPER)
        # chance marker
        cx = x0 + 250 + int(440 / 3)
        d.line([(cx, 370), (cx, 940)], fill=(201, 170, 185), width=3)
        text(d, (cx, 950), "chance", REG(26), INK2, anchor="ma", alpha=appear(t, 1), bg=PAPER)
    return img


def b3_two(t):  # 9 s
    img = BG_DARK.copy()
    d = ImageDraw.Draw(img)
    tot = N["correct_total"]
    dep = N["order_dependent_total"]
    shown = int(round(dep * min(1, max(0, (t - 0.8) / 1.2))))
    text(d, (W / 2, 250), f"{shown} / {tot}", DISP(260), ROSE_L, anchor="ma", alpha=appear(t, 0.2), bg=(70, 38, 75))
    para(d, (360, 600), "correct answers that actually needed the frames in the right order", SEMI(54), (255, 241, 246), 1200,
         alpha=appear(t, 1.6), bg=(75, 40, 80))
    text(d, (W / 2, 860), "Qwen2.5-VL-3B and 7B · 180 crash questions each", REG(36), (228, 195, 214), anchor="ma",
         alpha=appear(t, 3), bg=(80, 42, 84))
    return img


def b4_end(t):  # 6 s
    img = BG_LIGHT.copy()
    d = ImageDraw.Draw(img)
    text(d, (W / 2, 240), "Before trusting an AI's crash explanation:", DISP(70), INK, anchor="ma", alpha=appear(t, 0), bg=PAPER)
    text(d, (W / 2, 380), "it should beat a no-video baseline,", SEMI(56), ROSE, anchor="ma", alpha=appear(t, 0.6), bg=PAPER)
    text(d, (W / 2, 470), "and get worse when the video is scrambled.", SEMI(56), ROSE, anchor="ma", alpha=appear(t, 1.2), bg=PAPER)
    a = appear(t, 2.2)
    text(d, (W / 2, 700), "Divya Rajasekar · CMPE 249 · San José State University", BOLD(44), INK, anchor="ma", alpha=a, bg=PAPER2)
    text(d, (W / 2, 780), "github.com/divya-run/temporal-causal-vlm-crash", SEMI(40), ROSE, anchor="ma", alpha=a, bg=PAPER2)
    return img


def lower_third():
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x, y = 90, 860
    name, sub = "Divya Rajasekar", "MS Software Engineering · SJSU · CMPE 249"
    w = max(d.textlength(name, font=BOLD(56)), d.textlength(sub, font=REG(32))) + 80
    d.rounded_rectangle([x, y, x + w, y + 150], 36, fill=(255, 244, 246, 235))
    d.rounded_rectangle([x, y, x + 14, y + 150], 7, fill=ROSE + (255,))
    d.text((x + 44, y + 22), name, font=BOLD(56), fill=INK + (255,))
    d.text((x + 44, y + 94), sub, font=REG(32), fill=INK2 + (255,))
    im.save(f"{OUT}/lower_third.png")


SCENES = [("b1_reveal", b1_reveal, 12.0), ("b2_probes", b2_probes, 12.0), ("b3_two", b3_two, 9.0), ("b4_end", b4_end, 6.0)]


def render(name, fn, dur):
    tmp = f"{OUT}/{name}.tmp.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", tmp]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(int(round(dur * FPS))):
        p.stdin.write(fn(i / FPS).tobytes())
    p.stdin.close()
    if p.wait() == 0:
        os.replace(tmp, f"{OUT}/{name}.mp4")


if __name__ == "__main__":
    lower_third()
    if sys.argv[1:] == ["stills"]:
        for name, fn, dur in SCENES:
            fn(dur * 0.9).save(f"{OUT}/still_{name}.jpg", quality=85)
        sys.exit()
    for name, fn, dur in SCENES:
        render(name, fn, dur)
        print("rendered", name, flush=True)
