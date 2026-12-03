"""T23 two-minute demo video: drawn frame by frame with PIL, one mp4 per scene, joined with concat."""
import math
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1920, 1080, 30
OUT = os.environ.get("T23_VIDEO_OUT", "video/scenes")
VID = os.environ.get("T23_VIDEOS", "data/M4R/land_space/short/videos")
os.makedirs(OUT, exist_ok=True)

F = "/usr/share/fonts/opentype/inter/"
def font(name, size):
    return ImageFont.truetype(F + name, size)
DISP = lambda s: font("InterDisplay-Bold.otf", s)
BOLD = lambda s: font("Inter-Bold.otf", s)
SEMI = lambda s: font("Inter-SemiBold.otf", s)
REG = lambda s: font("Inter-Regular.otf", s)

NIGHT = (20, 26, 36)
NIGHT2 = (31, 39, 51)
PAPER = (245, 242, 236)
INK = (21, 24, 30)
INK2 = (91, 98, 112)
LIGHT = (238, 240, 243)
MUTED = (154, 163, 177)
BLUE = (37, 125, 224)
BLUE_L = (111, 176, 255)
ORANGE = (232, 105, 42)
GRAY = (110, 110, 110)
GRAY_L = (207, 203, 195)
GREEN = (46, 160, 90)


def ease(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


def appear(t, start, dur=0.5):
    return ease((t - start) / dur)


def text(d, xy, s, f, fill, anchor="la", alpha=1.0, bg=None):
    if alpha <= 0:
        return
    if alpha < 1:
        base = bg if bg else (0, 0, 0)
        fill = tuple(int(b + (c - b) * alpha) for c, b in zip(fill, base))
    d.text(xy, s, font=f, fill=fill, anchor=anchor)


def wrap(d, s, f, width):
    words, lines, cur = s.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if d.textlength(trial, font=f) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def para(d, xy, s, f, fill, width, lh=1.3, alpha=1.0, bg=None):
    x, y = xy
    for ln in wrap(d, s, f, width):
        text(d, (x, y), ln, f, fill, alpha=alpha, bg=bg)
        y += int(f.size * lh)
    return y


def load_clip(scene, size=(1920, 1080)):
    cap = cv2.VideoCapture(f"{VID}/{scene}.mp4")
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).resize(size, Image.LANCZOS))
    return out


CLIP2 = load_clip("000002")                      # 50 frames, 10 fps
SMALL2 = [im.resize((448, 252), Image.LANCZOS) for im in CLIP2]
IDX4 = [0, 12, 25, 37]


def dim(im, k):
    return Image.blend(im, Image.new("RGB", im.size, (0, 0, 0)), k)


def caption_bar(img, s, t0, t, size=50):
    a = appear(t, t0, 0.4)
    if a <= 0:
        return
    d = ImageDraw.Draw(img, "RGBA")
    f = SEMI(size)
    tw = d.textlength(s, font=f)
    pad = 28
    x0 = (W - tw) / 2 - pad
    y0 = H - 190 + (1 - a) * 20
    d.rounded_rectangle([x0, y0, x0 + tw + 2 * pad, y0 + size + 36], 16, fill=(10, 12, 16, int(205 * a)))
    d.text((W / 2, y0 + 18 + size / 2), s, font=f, fill=(255, 255, 255, int(255 * a)), anchor="mm")


# ---------------------------------------------------------------- scenes
def s1_hook(t):  # 0-9 s: real clip, slowed to fill
    k = min(len(CLIP2) - 1, int(t / 9.0 * len(CLIP2)))
    img = CLIP2[k].copy()
    caption_bar(img, "A dashcam. Five seconds. A crash.", 0.3, t)
    if t > 4.8:
        img = CLIP2[k].copy()
        caption_bar(img, "Can a small AI model explain what just happened?", 4.8, t)
    return img


def s2_question(t):  # 9 s: 4 frames + question + answer
    img = Image.new("RGB", (W, H), NIGHT)
    d = ImageDraw.Draw(img)
    for i, k in enumerate(IDX4):
        a = appear(t, 0.1 + 0.15 * i)
        x = 128 + i * (404 + 16)
        fr = SMALL2[k].resize((404, 227))
        img.paste(dim(fr, 1 - a), (x, 150))
        text(d, (x, 392), f"frame {i + 1}", REG(28), MUTED, alpha=a, bg=NIGHT)
    text(d, (128, 70), "What Qwen2.5-VL-3B sees: 4 frames", SEMI(36), BLUE_L, alpha=appear(t, 0), bg=NIGHT)
    y = 470
    a = appear(t, 1.0)
    y = para(d, (128, y), "“How many cars are observed in the opposite direction of the big truck before collision?”",
             SEMI(50), LIGHT, 1664, alpha=a, bg=NIGHT)
    opts = [("A", "[8,11]"), ("C", "[0,3]"), ("B", "[4,7]")]
    for i, (L, c) in enumerate(opts):
        a = appear(t, 2.0 + 0.2 * i)
        x = 128 + i * 420
        d.rounded_rectangle([x, y + 30, x + 380, y + 130], 18, fill=NIGHT2)
        text(d, (x + 30, y + 55), f"{L}.  {c}", BOLD(48), LIGHT, alpha=a, bg=NIGHT2)
    if t > 4.0:
        a = appear(t, 4.0)
        x = 128 + 2 * 420
        d.rounded_rectangle([x - 4, y + 26, x + 384, y + 134], 20, outline=GREEN, width=6)
        text(d, (128, y + 190), "Model answers “B”.  Correct.", BOLD(56), GREEN, alpha=a, bg=NIGHT)
    if t > 6.2:
        text(d, (128, y + 280), "But did it actually watch the video?", BOLD(56), ORANGE, alpha=appear(t, 6.2), bg=NIGHT)
    return img


def s3_title(t):  # 7 s
    img = Image.new("RGB", (W, H), BLUE)
    d = ImageDraw.Draw(img)
    a = appear(t, 0.2, 0.7)
    text(d, (128, 240 + 30 * (1 - a)), "DO COMPACT VLMs", DISP(130), (255, 255, 255), alpha=a, bg=BLUE)
    text(d, (128, 390 + 30 * (1 - a)), "WATCH THE CRASH?", DISP(130), (255, 255, 255), alpha=a, bg=BLUE)
    b = appear(t, 1.2)
    text(d, (128, 600), "Four tests on 180 crash-video questions, Qwen2.5-VL-3B (4-bit)", SEMI(46), (219, 233, 251), alpha=b, bg=BLUE)
    c = appear(t, 2.0)
    text(d, (128, 820), "Divya Rajasekar", BOLD(48), (255, 255, 255), alpha=c, bg=BLUE)
    text(d, (128, 885), "CMPE 249 Intelligent Autonomous Systems · San José State University · Fall 2026", REG(34), (219, 233, 251), alpha=c, bg=BLUE)
    return img


def bars_scene(t, title, sub, groups, series, note, test_no):
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    text(d, (128, 90), f"TEST {test_no}", BOLD(34), BLUE, alpha=appear(t, 0), bg=PAPER)
    text(d, (128, 140), title, DISP(76), INK, alpha=appear(t, 0.1), bg=PAPER)
    para(d, (128, 245), sub, REG(40), INK2, 1660, alpha=appear(t, 0.4), bg=PAPER)
    base, top = 860, 470
    scale = (base - top) / 100
    gx0, gw = 260, 560
    d.line([(160, base), (W - 160, base)], fill=GRAY_L, width=3)
    for gi, gname in enumerate(groups):
        cx = gx0 + gi * gw + gw / 2 - 140
        text(d, (cx + 140, base + 30), gname, SEMI(44), INK, anchor="ma", alpha=appear(t, 0.5), bg=PAPER)
        for si, (lab, col, vals) in enumerate(series):
            v = vals[gi]
            a = appear(t, 1.0 + 0.35 * si + 0.15 * gi, 0.9)
            x = cx + si * 105
            if v is None:
                continue
            hgt = v * scale * a
            d.rounded_rectangle([x, base - hgt, x + 90, base], 8, fill=col)
            if a > 0.9:
                text(d, (x + 45, base - hgt - 50), f"{v:.0f}", BOLD(38), INK, anchor="ma", bg=PAPER)
    lx = 160
    for lab, col, _ in series:
        d.rounded_rectangle([lx, 380, lx + 30, 410], 6, fill=col)
        text(d, (lx + 44, 376), lab, REG(32), INK, alpha=appear(t, 0.6), bg=PAPER)
        lx += 60 + d.textlength(lab, font=REG(32))
    text(d, (W - 160, 420), "Spatial: invalid run, see test 3", REG(30), INK2, anchor="ra", alpha=appear(t, 0.6), bg=PAPER)
    if note and t > 3.4:
        a = appear(t, 3.4)
        d.rounded_rectangle([160, 960, W - 160, 1040], 18, fill=INK)
        text(d, (W / 2, 1000), note, BOLD(40), (255, 255, 255), anchor="mm", alpha=a, bg=INK)
    return img


def s4_blind(t):  # 12 s
    return bars_scene(
        t, "Take the video away", "A rule that never sees the clip: pick the answer that was most often right on 1,440 other questions.",
        ["Temporal", "Intent / goal"],
        [("Always “A”", GRAY_L, [33, 33]), ("Blind text prior", GRAY, [37, 67]), ("Qwen2.5-VL-3B", BLUE, [47, 58])],
        "No significant difference from the blind rule (McNemar p = 0.31, 0.33)", 1)


def s5_letter(t):  # 12 s
    img = Image.new("RGB", (W, H), NIGHT)
    d = ImageDraw.Draw(img)
    text(d, (128, 90), "TEST 2", BOLD(34), BLUE_L, alpha=appear(t, 0), bg=NIGHT)
    text(d, (128, 140), "Its favourite answer is the letter “A”", DISP(76), LIGHT, alpha=appear(t, 0.1), bg=NIGHT)
    # grid of 60 answers: 51 A, 6 B, 3 C, revealed one by one
    seq = ["A"] * 51 + ["B"] * 6 + ["C"] * 3
    rng = np.random.RandomState(3)
    rng.shuffle(seq)
    n = int(min(60, max(0, (t - 0.6) * 30)))
    for i in range(n):
        r, c = divmod(i, 15)
        x, y = 128 + c * 66, 300 + r * 80
        col = BLUE if seq[i] == "A" else (70, 80, 96)
        d.rounded_rectangle([x, y, x + 56, y + 66], 10, fill=col)
        text(d, (x + 28, y + 33), seq[i], BOLD(36), (255, 255, 255), anchor="mm")
    text(d, (128, 640), "60 temporal answers · correct key: 20 A, 20 B, 20 C", REG(38), MUTED, alpha=appear(t, 2.8), bg=NIGHT)
    rx = 1180
    a = appear(t, 4.0)
    text(d, (rx, 300), "51 / 60", DISP(120), BLUE_L, alpha=a, bg=NIGHT)
    text(d, (rx, 440), "answers were “A”", SEMI(40), LIGHT, alpha=a, bg=NIGHT)
    b = appear(t, 6.0)
    text(d, (rx, 540), "20 / 20", DISP(80), LIGHT, alpha=b, bg=NIGHT)
    text(d, (rx + 300, 562), "right when key is A", REG(34), MUTED, alpha=b, bg=NIGHT)
    text(d, (rx, 640), "8 / 40", DISP(80), ORANGE, alpha=appear(t, 7.0), bg=NIGHT)
    text(d, (rx + 300, 662), "right otherwise", REG(34), MUTED, alpha=appear(t, 7.0), bg=NIGHT)
    c = appear(t, 8.6)
    para(d, (128, 800), "Below chance whenever the answer isn’t A. The letters are shuffled against the answers in this "
                       "dataset, so this is a bias for the letter itself, not for the first option.", SEMI(42), LIGHT, 1660, alpha=c, bg=NIGHT)
    return img


def s6_bug(t):  # 13 s
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    text(d, (128, 90), "TEST 3 · READ THE RAW OUTPUTS", BOLD(34), BLUE, alpha=appear(t, 0), bg=PAPER)
    text(d, (128, 140), "Spatial score: 0 / 60", DISP(76), INK, alpha=appear(t, 0.1), bg=PAPER)
    n = int(min(60, max(0, (t - 0.8) * 40)))
    for i in range(n):
        r, c = divmod(i, 20)
        x, y = 128 + c * 58, 270 + r * 66
        d.rounded_rectangle([x, y, x + 48, y + 56], 8, fill=ORANGE)
        text(d, (x + 24, y + 28), "C", BOLD(32), (255, 255, 255), anchor="mm")
    a = appear(t, 2.6)
    text(d, (128, 500), "The model said “C” every time. There is no option C.", SEMI(46), INK, alpha=a, bg=PAPER)
    b = appear(t, 4.4)
    d.rounded_rectangle([128, 590, 900, 820], 20, fill=(255, 253, 249), outline=GRAY_L, width=3)
    text(d, (160, 615), "Bug 1: the prompt", BOLD(40), ORANGE, alpha=b, bg=(255, 253, 249))
    para(d, (160, 675), "Asked for “A, B, or C” on a left/right question.", REG(36), INK2, 700, alpha=b, bg=(255, 253, 249))
    c = appear(t, 6.6)
    d.rounded_rectangle([960, 590, 1792, 820], 20, fill=(255, 253, 249), outline=GRAY_L, width=3)
    text(d, (992, 615), "Bug 2: the quick fix", BOLD(40), ORANGE, alpha=c, bg=(255, 253, 249))
    para(d, (992, 675), "“A means left” — but clip 2 lists “B. left, A. right”. Wrong on 28 of 60.", REG(36), INK2, 770, alpha=c, bg=(255, 253, 249))
    e = appear(t, 9.0)
    d.rounded_rectangle([128, 870, 1792, 990], 20, fill=INK)
    text(d, (W / 2, 930), "Fix: score only each question’s real option letters", BOLD(44), (255, 255, 255), anchor="mm", alpha=e, bg=INK)
    return img


def s7_clock(t):  # 13 s
    img = Image.new("RGB", (W, H), NIGHT)
    d = ImageDraw.Draw(img)
    text(d, (128, 90), "TEST 4 · A LEAK IN THE SHUFFLE TEST", BOLD(34), BLUE_L, alpha=appear(t, 0), bg=NIGHT)
    text(d, (128, 140), "Shuffle the frames… the clock still tells the order", DISP(70), LIGHT, alpha=appear(t, 0.1), bg=NIGHT)
    order = [0, 1, 2, 3]
    shuffled = [2, 0, 3, 1]
    phase = appear(t, 2.5, 1.2)
    masked = t > 8.5
    for slot in range(4):
        src_from = order[slot]
        # each frame k moves from its ordered slot to its shuffled slot
    for k in range(4):
        s0 = k
        s1 = shuffled.index(k)
        pos = s0 + (s1 - s0) * phase
        x = int(128 + pos * 420)
        fr = SMALL2[IDX4[k]].resize((404, 227))
        if masked:
            fr = fr.copy()
            fd = ImageDraw.Draw(fr)
            m = int(0.12 * 227)
            fd.rectangle([0, 0, 404, m], fill=(0, 0, 0))
            fd.rectangle([0, 227 - m, 404, 227], fill=(0, 0, 0))
        img.paste(fr, (x, 330 + int(math.sin(phase * math.pi) * -40 * (1 if k % 2 else -1))))
        if 4.5 < t < 8.5 and not masked:
            d.rounded_rectangle([x + 70, 330, x + 340, 362], 6, outline=ORANGE, width=4)
    a = appear(t, 4.5)
    if t < 8.5:
        para(d, (128, 640), "51 of 60 clips burn a date and time into every frame. A model can read the order "
                            "instead of understanding motion.", SEMI(44), LIGHT, 1660, alpha=a, bg=NIGHT)
    else:
        para(d, (128, 640), "Control added: black out the clock strip, then shuffle. Now order can only come "
                            "from what moves in the scene.", SEMI(44), BLUE_L, 1660, alpha=appear(t, 8.6), bg=NIGHT)
    return img


def s8_pipeline(t):  # 14 s
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    text(d, (128, 90), "WHAT'S BUILT", BOLD(34), BLUE, alpha=appear(t, 0), bg=PAPER)
    text(d, (128, 140), "One notebook runs every probe on a free GPU", DISP(72), INK, alpha=appear(t, 0.1), bg=PAPER)
    items = [("Order probes", "shuffle · reverse · 1 frame · no video"),
             ("Ablations", "2 / 4 / 8 frames · clock mask · re-lettered options"),
             ("Repairs", "R1 timeline-first prompting · R2 YOLO11 + ByteTrack evidence"),
             ("Scoring", "one forward pass, probability over the real option letters only"),
             ("Stats", "95% intervals, exact McNemar tests, flip rate, order sensitivity")]
    for i, (h, s) in enumerate(items):
        a = appear(t, 0.8 + 0.7 * i)
        y = 290 + i * 118
        d.rounded_rectangle([128, y, 1792, y + 98], 18, fill=(255, 253, 249), outline=GRAY_L, width=2)
        text(d, (168, y + 28), h, BOLD(42), BLUE, alpha=a, bg=(255, 253, 249))
        text(d, (560, y + 32), s, REG(38), INK, alpha=a, bg=(255, 253, 249))
    b = appear(t, 5.5)
    para(d, (128, 905), "Rule set in advance: a repair only counts if accuracy goes up AND the model gets more upset "
                        "by shuffled video.", SEMI(40), INK2, 1660, alpha=b, bg=PAPER)
    return img


def s9_end(t):  # 14 s
    img = Image.new("RGB", (W, H), NIGHT)
    d = ImageDraw.Draw(img)
    a = appear(t, 0.2, 0.7)
    text(d, (128, 160), "Before you trust an AI’s", DISP(96), LIGHT, alpha=a, bg=NIGHT)
    text(d, (128, 275), "crash explanation:", DISP(96), LIGHT, alpha=a, bg=NIGHT)
    for i, s in enumerate(["It must beat a rule that never saw the video.",
                           "It must get worse when the video is scrambled.",
                           "With on-screen clocks hidden."]):
        b = appear(t, 1.8 + 1.2 * i)
        text(d, (128, 450 + i * 90), f"{i + 1}", DISP(60), BLUE_L, alpha=b, bg=NIGHT)
        text(d, (210, 458 + i * 90), s, SEMI(52), LIGHT, alpha=b, bg=NIGHT)
    c = appear(t, 6.5)
    d.line([(128, 800), (1792, 800)], fill=(44, 54, 68), width=2)
    text(d, (128, 840), "Divya Rajasekar · CMPE 249 · SJSU", BOLD(44), LIGHT, alpha=c, bg=NIGHT)
    text(d, (128, 910), "github.com/divya-run/temporal-causal-vlm-crash", SEMI(40), BLUE_L, alpha=c, bg=NIGHT)
    return img


SCENES = [("01_hook", s1_hook, 9.0), ("02_question", s2_question, 10.0), ("03_title", s3_title, 6.5),
          ("04_blind", s4_blind, 13.0), ("05_letter", s5_letter, 14.0), ("06_bug", s6_bug, 14.0),
          ("07_clock", s7_clock, 14.0), ("08_pipeline", s8_pipeline, 13.0), ("09_end", s9_end, 12.0)]


def fade(img, t, dur, k=0.35):
    a = min(1, t / k, (dur - t) / k)
    if a >= 1:
        return img
    return Image.blend(Image.new("RGB", img.size, (0, 0, 0)), img, max(0, a))


def render(name, fn, dur):
    tmp = f"{OUT}/{name}.tmp.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", tmp]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(int(round(dur * FPS))):
        t = i / FPS
        p.stdin.write(fade(fn(t), t, dur).tobytes())
    p.stdin.close()
    if p.wait() == 0:
        os.replace(tmp, f"{OUT}/{name}.mp4")


if __name__ == "__main__":
    which = sys.argv[1:]
    if which and which[0] == "stills":
        for name, fn, dur in SCENES:
            for frac in (0.5, 0.95):
                fn(dur * frac).save(f"{OUT}/still_{name}_{int(frac*100)}.jpg", quality=85)
        sys.exit()
    for name, fn, dur in SCENES:
        if not which or name in which:
            render(name, fn, dur)
            print("rendered", name, flush=True)
    with open(f"{OUT}/list.txt", "w") as f:
        for name, _, _ in SCENES:
            f.write(f"file '{name}.mp4'\n")
    print("total", sum(d for _, _, d in SCENES), "s")
