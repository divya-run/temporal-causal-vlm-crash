# 2-minute demo video

`make_video.py` draws the 1:45 demo (1920x1080, 30 fps) from the real clip 000002 and the E1 numbers,
one mp4 per scene, then joins them:

```bash
python video/make_video.py            # writes video/scenes/*.mp4 and list.txt
cd video/scenes && ffmpeg -f concat -safe 0 -i list.txt -c copy ../T23-demo-video.mp4
```

The video has on-screen captions and no sound. Optional voice-over, one line per scene (about 105 s):

| Time | Scene | Say |
|---|---|---|
| 0:00 | Dashcam clip | "Five seconds of dashcam video, ending in a crash. Can a small AI model explain what happened?" |
| 0:09 | Question | "Qwen2.5-VL, three billion parameters, sees four frames and answers B. Correct. But did it actually watch?" |
| 0:19 | Title | "I ran four tests on 180 crash questions to find out." |
| 0:26 | Test 1 | "First, take the video away. A rule that only reads the question does as well as the model. No significant difference." |
| 0:39 | Test 2 | "Second: its favourite answer is the letter A. Fifty-one of sixty. When the right answer isn't A, it gets eight of forty, worse than guessing." |
| 0:53 | Test 3 | "Third, a zero out of sixty that was really two bugs: a prompt offering an option C that didn't exist, and a quick fix that mapped letters wrong." |
| 1:07 | Test 4 | "Fourth, most clips print a clock on every frame, so shuffling frames doesn't hide the order. I added a masked control." |
| 1:21 | Pipeline | "Everything runs from one notebook on a free GPU, with the success rule written down before any repair runs." |
| 1:34 | Takeaway | "Before you trust an AI's crash explanation: it must beat a no-video baseline, and it must break when the video is scrambled." |
