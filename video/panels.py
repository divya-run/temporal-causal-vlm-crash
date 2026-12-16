"""Side-panel overlays and the opening title card for the demo video.

The takes were filmed upright, so the 16:9 frame has blurred strips left and right of the
speaker. These overlays use that space: a chapter guide on the left, key points on the right,
both outside the face area. Every number comes from results/final_numbers.json.

    python video/panels.py     # writes video/broll/panels/*.png and video/broll/b0_intro.mp4
"""
import os
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(__file__))
import broll as B  # noqa: E402

W, H = B.W, B.H
OUT = f"{B.OUT}/panels"
N = B.N
FACE_X0, FACE_X1 = 656, 1264          # an upright 1080x1920 take scaled to 1080 high
RX0, RX1 = 1300, 1884                 # right panel card
CHAPTERS = ["Setup", "Question", "Finding", "Takeaway"]


def wrap(d, s, font, width):
    lines, cur = [], ""
    for w in s.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=font) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur]


def chapter_png(active):
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x, y = 60, 90
    d.rounded_rectangle([x, y, x + 520, y + 470], 36, fill=(255, 244, 246, 225))
    d.text((x + 40, y + 34), "Does the AI watch", font=B.BOLD(40), fill=B.INK + (255,))
    d.text((x + 40, y + 84), "the crash?", font=B.BOLD(40), fill=B.INK + (255,))
    for i, name in enumerate(CHAPTERS):
        yy = y + 160 + i * 72
        on = i == active
        if on:
            d.rounded_rectangle([x + 28, yy - 8, x + 492, yy + 54], 27, fill=B.ROSE + (255,))
        num_col = (255, 255, 255, 255) if on else B.INK2 + (170,)
        d.text((x + 52, yy), f"{i + 1}", font=B.BOLD(38), fill=num_col)
        d.text((x + 100, yy), name, font=B.SEMI(38) if not on else B.BOLD(38),
               fill=(255, 255, 255, 255) if on else B.INK2 + (170,))
    return im


def card_png(label, headline, lines=(), y=110, ticks=False):
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pad, inner = 40, RX1 - RX0 - 80
    hl = wrap(d, headline, B.BOLD(52), inner)
    body = [wrap(d, s, B.SEMI(36), inner - (44 if ticks else 0)) for s in lines]
    h = pad + 50 + 64 * len(hl) + (24 if lines else 0) + sum(48 * len(b) + 14 for b in body) + pad
    d.rounded_rectangle([RX0, y, RX1, y + h], 36, fill=(255, 255, 255, 236))
    lw = d.textlength(label, font=B.BOLD(28)) + 40
    d.rounded_rectangle([RX0 + pad, y + pad, RX0 + pad + lw, y + pad + 44], 22, fill=B.ROSE + (255,))
    d.text((RX0 + pad + 20, y + pad + 7), label, font=B.BOLD(28), fill=(255, 255, 255, 255))
    yy = y + pad + 66
    for line in hl:
        d.text((RX0 + pad, yy), line, font=B.BOLD(52), fill=B.INK + (255,))
        yy += 64
    yy += 24 if lines else 0
    for b in body:
        for j, line in enumerate(b):
            if ticks and j == 0:
                d.text((RX0 + pad, yy), "✓", font=B.BOLD(36), fill=B.ROSE + (255,))
            d.text((RX0 + pad + (44 if ticks else 0), yy), line, font=B.SEMI(36), fill=B.INK2 + (255,))
            yy += 48
        yy += 14
    return im


def chip_png(lines, y=820):
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    h = 40 + 46 * len(lines)
    d.rounded_rectangle([RX0, y, RX1, y + h], 30, fill=B.PLUM + (235,))
    for i, s in enumerate(lines):
        d.text((RX0 + 34, y + 20 + 46 * i), s, font=B.SEMI(32) if i else B.BOLD(32),
               fill=(255, 241, 246, 255) if i == 0 else B.ROSE_L + (255,))
    return im


def intro(t):  # 4.5 s opening card: the problem, before the speaker appears
    img = B.BG_DARK.copy()
    d = ImageDraw.Draw(img)
    k = int((t * 10) % len(B.mv.CLIP2))
    B.rounded_paste(img, B.mv.CLIP2[k].resize((720, 405)), (130, 337))
    light = (255, 241, 246)
    B.text(d, (940, 300), "AI is being trusted to", B.SEMI(48), light, alpha=B.appear(t, 0.2), bg=(70, 38, 75))
    B.text(d, (940, 362), "explain car crashes.", B.SEMI(48), light, alpha=B.appear(t, 0.2), bg=(72, 39, 77))
    B.text(d, (940, 470), "But does it actually", B.DISP(70), B.ROSE_L, alpha=B.appear(t, 1.2), bg=(74, 40, 79))
    B.text(d, (940, 556), "watch the video?", B.DISP(70), B.ROSE_L, alpha=B.appear(t, 1.2), bg=(76, 41, 80))
    B.text(d, (940, 700), "Divya Rajasekar · CMPE 249 · San José State University", B.REG(32), (228, 195, 214),
           alpha=B.appear(t, 2.2), bg=(80, 42, 84))
    return img


def main():
    os.makedirs(OUT, exist_ok=True)
    for i in range(4):
        chapter_png(i).save(f"{OUT}/ch{i + 1}.png")
    tot, dep = N["families_correct_total"], N["families_order_dependent_total"]
    cards = {
        "t1_setup": card_png("THE SETUP", "A real dashcam crash.", ["I asked an AI model a question about it, and it answered correctly."]),
        "t1_surprise": card_png("THE SURPRISE", "Same answer. Every time.", ["Frames shuffled, played backwards, or no video at all."]),
        "t2_question": card_png("THE QUESTION", "Did the AI actually watch the video?", ["5 AI models · 4 families", "180 dashcam crash questions"]),
        "t2_tests": card_png("ONE CHANGE AT A TIME", "Four tests per question",
                             ["Frames shuffled", "Frames backwards", "Only one frame", "No video at all"], ticks=True),
        "t3_finding": card_png("THE FINDING", "Scrambling the video barely mattered.",
                               [f"Only {dep} of {tot} correct answers needed the right order."]),
        "t3_prior": card_png("AND", "A rule that never sees the video beat every model on intent questions."),
        "t4_takeaway": card_png("THE TAKEAWAY", "Before trusting an AI to explain a crash, check that it:",
                                ["does better with the video than without", "gets worse when the video is scrambled"], ticks=True),
    }
    for name, im in cards.items():
        im.save(f"{OUT}/{name}.png")
    chip_png(["Code + paper on GitHub", "github.com/divya-run/", "temporal-causal-vlm-crash"]).save(f"{OUT}/t4_github.png")
    B.render("b0_intro", intro, 4.5)
    print("panels and intro written")


if __name__ == "__main__":
    main()
