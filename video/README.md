# 2-minute video (course rule: <= 2:00, >= 1:00 of you on camera, your name on screen)

1. Record five short takes of yourself (see the script below) and put them in `video/takes/`.
2. Build the cutaway scenes (numbers come from `results/final_numbers.json`):
   `T23_VIDEOS=data/M4R/land_space/short/videos python video/broll.py`
3. Copy `video/plan.example.json` to `video/plan.json`, set trims and where each cutaway starts.
4. `python video/assemble.py video/plan.json` -> `video/T23_final_video.mp4`.
   It prints total length and seconds on camera, and stops if the video is over 120 s or under 62 s on camera.

`make_video.py` is the earlier fully animated version (no presenter), kept for history.

## On-camera script (about 100 s spoken)

| Take | Cutaway while you keep talking | Say |
|---|---|---|
| 1 | dashcam clip + B/B/B/B | "Hi, I'm Divya Rajasekar. This is five seconds of a real dashcam crash. I asked an AI model how many cars passed before the collision, and it got it right. Then I shuffled the frames, played them backwards, and finally took the video away completely. Same answer, every time." |
| 2 | bar chart | "So my question was: when an AI answers a crash question correctly, did it actually watch the video? I tested two Qwen vision-language models, a 3B and a 7B, on 180 questions from the AccidentBench crash benchmark, changing one thing at a time: shuffled frames, reversed frames, one frame, or no video at all." |
| 3 | "2 / 190" | "Scrambling the video barely changed anything. Out of 190 correct answers across both models, only two needed the frames in the right order. The small model did just as well with no video, and a simple rule that never looks at the video beat both models on intent questions." |
| 4 | none | "I also tried two fixes: making the model write a timeline first, and giving it object-tracking data. Neither helped. And reading the raw outputs caught two bugs in my own evaluation, which taught me to check the data, not just the score." |
| 5 | none, then end card | "The takeaway: before we trust an AI to explain a crash, it should do better with the video than without it, and get worse when the video is scrambled. My code and paper are on GitHub. Thanks for watching!" |
