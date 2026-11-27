# BestPics

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/amandiofr)

A Windows tool for bird photographers. Point it at the folder of a photo outing (RAW or JPEG, a few hundred shots) and it copies the best pictures into a `BestPics` sub-folder: sharp, close, eye visible, nothing in front of the bird, and only the best frame of each burst.

## Why BestPics?

After an outing you come home with 500 photos: many are blurry, the bird has turned its head, a branch is in the way, and bursts give you twenty nearly identical frames. Sorting them by hand takes an evening.

BestPics looks at each photo the way a bird photographer would:

| What it checks | How |
|---|---|
| **Sharpness** | Measured on the bird only (the head or the eye being sharp is enough), not on the background. Blurry photos are left out. |
| **Pose** | The eye is visible, the head is not turned away or tucked under a wing. |
| **Closeness** | How much of the frame the bird fills. |
| **Clear view** | No branches, twigs or reeds in front of the bird. |
| **Stands out** | The bird is sharp against a soft background, and its colours differ from its surroundings. |
| **Bursts** | Photos taken a few seconds apart that look alike form a group: only the best one is kept. |

Your files are never changed: the original RAW is copied as is, together with its JPEG twin (RAW + JPEG shooting) and its `.xmp` sidecar (Lightroom, darktable…). Everything runs on your PC; no photo is sent anywhere.

## Install

1. Download `BestPics.zip`: [click here](https://github.com/amandiofr/BestPics/releases/latest/download/BestPics.zip).
2. Unzip it where you want to keep it, for example in `Documents\BestPics`.
3. Double-click `install.bat`.

The installer sets up everything by itself: Python if it is missing, the libraries and the AI models (about 1.2 GB to download, 5 to 15 minutes depending on your connection). At the end, a **BestPics** icon appears on your desktop.

> No graphics card needed: BestPics runs on the processor. Windows 10 or 11.

To uninstall it: delete the folder and the desktop icon.

## Use

1. **Drag the folder** of your outing onto the **BestPics** icon on the desktop (or double-click the icon and pick the folder).
2. **Wait**: about 3 seconds per photo on a laptop, so roughly 25 minutes for 500 photos. A window shows the progress.
3. **Look at the result**: the chosen photos are in the `BestPics` sub-folder, and a report opens in your browser. It shows every photo, grouped by burst, with its score, the bird framed in yellow and the reason it was kept or left out.

Running it again on the same folder is instant: the analysis is remembered, only the choice is redone.

> The program's messages and report are in French.

## Options

For more control, run it from a command prompt in the BestPics folder:

```
.venv\Scripts\python bestpics.py "D:\Photos\2026-11-22 Marais" --min-score 60 --max 40
```

| Option | Effect |
|---|---|
| `--min-score 60` | Stricter: minimum score out of 100 to keep a photo (default 50). |
| `--max 40` | Keep at most 40 photos. |
| `--burst-gap 4`, `--burst-sim 0.85` | When two photos count as the same burst (seconds apart, likeness 0–1). |
| `--scene-gap 300`, `--scene-sim 0.93` | Same, for a bird that stays in place for several minutes. |
| `--dry-run` | Show the choice without copying anything. |
| `--reanalyse` | Ignore the remembered analysis. |

## How it works

- **RAW files** are read with [LibRaw](https://www.libraw.org/) (through rawpy): Canon CR2/CR3, Nikon NEF, Sony ARW, Olympus ORF, Fujifilm RAF, Panasonic RW2, DNG and more. The full-size preview stored in the RAW is used, which is fast.
- **The bird** is found and outlined with [YOLO11](https://github.com/ultralytics/ultralytics) segmentation.
- **Sharpness and background** come from the image itself (Laplacian on the bird, compared with the background).
- **Pose, clear view and overall quality** are judged by [OpenCLIP](https://github.com/mlfoundations/open_clip), which compares the bird to descriptions such as "a bird in profile with its eye clearly visible" or "a bird partially hidden behind branches".
- **Bursts** are grouped with the shooting time (EXIF) and how much the photos look alike.

## License

GPL-3.0
