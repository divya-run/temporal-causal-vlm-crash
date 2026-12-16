"""Assemble the final 2-minute video from your on-camera takes plus the cutaway scenes.

    python video/assemble.py video/plan.json  ->  video/T23_final_video.mp4

plan.json lists the takes in order. For each take you can trim it (start/end, seconds),
and cut away to one of the scenes in video/broll/ at a given second while your voice
keeps playing. Your name is shown on screen over every on-camera shot.

{
  "takes": [
    {"file": "video/takes/take1.mov", "start": 0.4, "end": 19.5, "broll": "b1_reveal", "broll_at": 7.0},
    {"file": "video/takes/take2.mov", "broll": "b2_probes", "broll_at": 9.0},
    ...
  ],
  "end_card": "b4_end"
}

The script prints how many seconds show your face and refuses to finish if the
video is over 120 s or has under 62 s on camera (course rule: >= 60 s).
"""
import json
import os
import subprocess
import sys

W, H, FPS = 1920, 1080, 30
BROLL = "video/broll"
TMP = "video/build"
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-r", str(FPS),
       "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2"]


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def has_audio(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                          "-of", "csv=p=0", path], capture_output=True, text=True).stdout
    return bool(out.strip())


def build_take(i, t):
    src = t["file"]
    start = float(t.get("start", 0))
    end = float(t.get("end", duration(src)))
    dur = end - start
    out = f"{TMP}/seg{i:02d}.mp4"
    lt_secs = dur if i == 0 else min(5.0, dur)
    inputs = ["-ss", f"{start}", "-t", f"{dur}", "-i", src, "-loop", "1", "-i", f"{BROLL}/lower_third.png"]
    # face shot: fill 16:9 with a blurred copy, then the take fitted on top (works for portrait and landscape)
    fc = (f"[0:v]fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=30:2,setsar=1[bg];"
          f"[0:v]fps={FPS},scale={W}:{H}:force_original_aspect_ratio=decrease,setsar=1[fg];"
          f"[bg][fg]overlay=(W-w)/2:(H-h)/2[face];"
          f"[1:v]format=rgba,fade=t=in:st=0.3:d=0.4:alpha=1,fade=t=out:st={max(0.5, lt_secs - 0.5)}:d=0.4:alpha=1[lt];"
          f"[face][lt]overlay=0:0:shortest=0:enable='between(t,0,{lt_secs})'[v0]")
    face_secs = dur
    last = "v0"
    # side-panel overlays: [png, from, to] in seconds of this take; they fade in and out
    for j, (png, t0, t1) in enumerate(t.get("overlays", [])):
        t1 = min(float(t1), dur)
        idx = 2 + j
        inputs += ["-loop", "1", "-i", png]
        fc += (f";[{idx}:v]format=rgba,fade=t=in:st={t0}:d=0.35:alpha=1,"
               f"fade=t=out:st={max(t0, t1 - 0.35)}:d=0.35:alpha=1[o{j}];"
               f"[{last}][o{j}]overlay=0:0:shortest=0:enable='between(t,{t0},{t1})'[w{j}]")
        last = f"w{j}"
    if t.get("broll"):
        b = f"{BROLL}/{t['broll']}.mp4"
        at = float(t.get("broll_at", 0))
        bd = min(duration(b), dur - at, float(t.get("broll_len", 1e9)))
        bidx = 2 + len(t.get("overlays", []))
        inputs += ["-i", b]
        fc += (f";[{bidx}:v]fps={FPS},trim=0:{bd},setpts=PTS-STARTPTS+{at}/TB[b];"
               f"[{last}][b]overlay=0:0:enable='between(t,{at},{at + bd})'[v1]")
        last = "v1"
        face_secs -= bd
    audio = "[0:a]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[a]" if has_audio(src) else None
    if audio:
        fc += ";" + audio
    cmd = ["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", fc, "-map", f"[{last}]"]
    cmd += ["-map", "[a]"] if audio else []
    cmd += ["-t", f"{dur}", *ENC, out]
    subprocess.run(cmd, check=True)
    return out, dur, face_secs


def build_card(name, i):
    src = f"{BROLL}/{name}.mp4"
    d = duration(src)
    out = f"{TMP}/seg{i:02d}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-f", "lavfi", "-i",
                    "anullsrc=channel_layout=stereo:sample_rate=48000", "-t", f"{d}", "-map", "0:v", "-map", "1:a",
                    *ENC, out], check=True)
    return out, d


def main(plan_path):
    plan = json.load(open(plan_path))
    os.makedirs(TMP, exist_ok=True)
    segs, total, face = [], 0.0, 0.0
    if plan.get("intro_card"):
        out, d = build_card(plan["intro_card"], 99)
        segs.append(out)
        total += d
    for i, t in enumerate(plan["takes"]):
        out, d, f = build_take(i, t)
        segs.append(out)
        total += d
        face += f
        print(f"take {i + 1}: {d:5.1f} s, on camera {f:5.1f} s")
    if plan.get("end_card"):
        out, d = build_card(plan["end_card"], len(segs))
        segs.append(out)
        total += d
    print(f"TOTAL {total:.1f} s, ON CAMERA {face:.1f} s")
    if total > 120:
        sys.exit(f"Too long: {total:.1f} s > 120 s. Trim takes (start/end) and run again.")
    if face < 62:
        sys.exit(f"Only {face:.1f} s on camera; the rule is at least 60 s. Move a cutaway later or shorten it.")
    with open(f"{TMP}/list.txt", "w") as fh:
        for s in segs:
            fh.write(f"file '{os.path.abspath(s)}'\n")
    final = plan.get("output", "video/T23_final_video.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{TMP}/list.txt",
                    "-c", "copy", "-movflags", "+faststart", final], check=True)
    print("wrote", final, f"({duration(final):.1f} s)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "video/plan.json")
