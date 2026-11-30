# BestBirdPics

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/amandiofr)

A Windows tool for bird photographers. Pick the folder of a photo outing (RAW or JPEG, a few hundred shots) and it copies the best pictures into a `BestBirdPics` sub-folder: sharp, close, eye visible, and only the best frame of each burst.

BestBirdPics speaks English or French, following your Windows language.

## Why BestBirdPics?

After an outing you come home with 500 photos: many are blurry, the bird has turned its head or fallen asleep, and bursts give you twenty nearly identical frames. Sorting them by hand takes an evening.

BestBirdPics looks at each photo the way a bird photographer would:

| What it checks | How |
|---|---|
| **Sharpness** | Measured on the bird only, at full resolution (the head or the eye being sharp is enough), not on the background. Blurry photos are left out. |
| **Pose** | The head is visible, in profile or facing you; not turned away, hidden or tucked into the feathers. A hidden head is a deal-breaker, like blur. |
| **Closeness** | How much of the frame the bird fills. |
| **Stands out** | The bird is sharp against a soft background, and its colours differ from its surroundings. |
| **Bursts** | Photos taken a few seconds apart that look alike form a group: only the best one is kept. |

Your files are never changed: the original RAW is copied as is, together with its JPEG twin (RAW + JPEG shooting) and its `.xmp` sidecar (Lightroom, darktable…). Everything runs on your PC; no photo is sent anywhere.

> **Not yet reliable:** spotting a thin branch crossing in front of the bird. Look at the report before deleting anything.

## Install

1. Download `BestBirdPics.zip`: [click here](https://github.com/amandiofr/BestBirdPics/releases/latest/download/BestBirdPics.zip).
2. Unzip it where you want to keep it, for example in `Documents\BestBirdPics`.
3. Double-click `install.bat`.

The installer sets up everything by itself: Python if it is missing, the libraries and the AI models (about 2 GB to download, 3 GB on disk, 10 to 20 minutes depending on your connection). At the end, a **BestBirdPics** icon appears on your desktop.

> No graphics card needed: BestBirdPics runs on the processor. Windows 10 or 11.

To uninstall it: delete the folder and the desktop icon.

## Use

1. **Double-click the BestBirdPics icon** on the desktop and **pick the folder** of your outing. BestBirdPics checks that it does contain photos; if not, it tells you and lets you pick another one.
2. **Sub-folders**: if some sub-folders also contain photos, BestBirdPics lists them and asks whether to process them too, or only the chosen folder. Each folder processed gets its own `BestBirdPics` sub-folder.
3. **Wait**: about 3 seconds per photo on a laptop, so roughly 25 minutes for 500 photos. A window shows the progress.
4. **Look at the result**: the chosen photos are in the `BestBirdPics` sub-folder, and a report opens in your browser. It shows every photo, grouped by burst, with its score, the bird framed in yellow and the reason it was kept or left out. When several folders were processed, a summary links to each report.

Running it again on the same folder is instant: the analysis is remembered, only the choice is redone.

## Options

For more control, run it from a command prompt in the BestBirdPics folder:

```
.venv\Scripts\python bestbirdpics.py "D:\Photos\2026-11-22 Marsh" --min-score 65 --max 40
```

| Option | Effect |
|---|---|
| `--subfolders` | Also process the sub-folders (each one separately). |
| `--min-score 65` | Stricter: minimum score out of 100 to keep a photo (default 55). |
| `--max 40` | Keep at most 40 photos per folder. |
| `--burst-gap 4`, `--burst-sim 0.85` | When two photos count as the same burst (seconds apart, likeness 0–1). |
| `--scene-gap 300`, `--scene-sim 0.93` | Same, for a bird that stays in place for several minutes. |
| `--lang en` | Force English (or `fr` for French) instead of the Windows language. |
| `--dry-run` | Show the choice without copying anything. |
| `--reanalyse` | Ignore the remembered analysis. |

## How it works

- **RAW files** are read with [LibRaw](https://www.libraw.org/) (through rawpy): Canon CR2/CR3, Nikon NEF, Sony ARW, Olympus ORF, Fujifilm RAF, Panasonic RW2, DNG and more. The full-size preview stored in the RAW is used, which is fast. The shooting time (to a hundredth of a second, CR3 included) is read from the EXIF data.
- **The bird** is found and outlined with [YOLO11](https://github.com/ultralytics/ultralytics) segmentation on a reduced image, then cut out of the full-resolution picture for the checks below.
- **Sharpness and background** come from the image itself: Laplacian on the bird at its native size (never enlarged, so scores compare across outings), and compared with the background.
- **Pose and overall quality** are judged by [OpenCLIP](https://github.com/mlfoundations/open_clip) ViT-L-14, which weighs simple pairs of descriptions such as "a bird with a visible eye" against "a bird whose eye cannot be seen".
- **Bursts** are grouped with the shooting time and how much the photos look alike.

The thresholds were tuned on real outings (Canon CR3, backlit wood pigeons in a bare tree) and on a set of free Wikimedia Commons photos: sharp portraits, birds seen from behind, asleep, blurry or hidden in leaves.

## License

GPL-3.0
