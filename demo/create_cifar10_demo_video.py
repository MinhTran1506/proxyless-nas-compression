# create_custom_demo_video.py
"""
Create a beautiful demo video from your own images in ./images/
- Each image shown for 3 seconds
- 30 FPS → 90 frames per image
- Sharp display + clean overlay with filename + index
- Output: custom_demo_input.mp4
"""

import cv2
import numpy as np
import os
from pathlib import Path

# -----------------------------
# Settings
# -----------------------------
IMAGE_DIR = Path("./images")
OUTPUT_PATH = "custom_demo_input.mp4"

FPS = 30
SECONDS_PER_IMAGE = 2
FRAMES_PER_IMAGE = FPS * SECONDS_PER_IMAGE

VIDEO_SIZE = 384
IMAGE_DISPLAY_SIZE = 256                     # sharp 8× upscale from typical small inputs
MARGIN = (VIDEO_SIZE - IMAGE_DISPLAY_SIZE) // 2

# Supported extensions
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp', '.jfif', '.avif'}

# -----------------------------
# Load and sort images
# -----------------------------
image_paths = sorted([
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in EXTENSIONS
])

if not image_paths:
    print(f"No images found in {IMAGE_DIR}! Please add some JPG/PNG files.")
    exit()

print(f"Found {len(image_paths)} images in {IMAGE_DIR}")
print(f"Generating video → {OUTPUT_PATH}")
print(f"Duration: {len(image_paths) * SECONDS_PER_IMAGE} seconds\n")

# Video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
writer = cv2.VideoWriter(
    OUTPUT_PATH, fourcc, FPS, (VIDEO_SIZE, VIDEO_SIZE)
)

# Background + border
bg = np.zeros((VIDEO_SIZE, VIDEO_SIZE, 3), dtype=np.uint8)
cv2.rectangle(bg,
              (MARGIN-10, MARGIN-10),
              (MARGIN+IMAGE_DISPLAY_SIZE+10, MARGIN+IMAGE_DISPLAY_SIZE+10),
              (90, 90, 90), 4)

for idx, img_path in enumerate(image_paths):
    # Read image
    img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        print(f"Warning: Could not read {img_path.name}, skipping...")
        continue

    # Resize to square while preserving aspect ratio → then pad
    h, w = img.shape[:2]
    scale = IMAGE_DISPLAY_SIZE / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Create square canvas
    canvas = np.zeros((IMAGE_DISPLAY_SIZE, IMAGE_DISPLAY_SIZE, 3), dtype=np.uint8)
    canvas[:new_h, :new_w] = resized

    # Or use NEAREST if you want pixel-perfect (for CIFAR-style small images)
    # canvas = cv2.resize(img, (IMAGE_DISPLAY_SIZE, IMAGE_DISPLAY_SIZE), interpolation=cv2.INTER_NEAREST)

    # Final frame
    frame = bg.copy()
    frame[MARGIN:MARGIN+IMAGE_DISPLAY_SIZE, MARGIN:MARGIN+IMAGE_DISPLAY_SIZE] = canvas

    # Text overlay
    filename = img_path.stem
    text1 = f"Image {idx+1:02d}/{len(image_paths)}"
    text2 = f"{filename}"

    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 0.8
    thick = 3

    # Shadow
    cv2.putText(frame, text1, (18, 335), font, scale, (0,0,0), thick+2)
    cv2.putText(frame, text2, (18, 365), font, scale, (0,0,0), thick+2)
    # Main text
    cv2.putText(frame, text1, (16, 333), font, scale, (255,255,255), thick)
    cv2.putText(frame, text2, (16, 363), font, scale, (120, 220, 255), thick)

    # Write 90 frames
    for _ in range(FRAMES_PER_IMAGE):
        writer.write(frame)

    print(f"  Added → {img_path.name}")

# Finalize
writer.release()
mins = len(image_paths) * 3 // 60
secs = len(image_paths) * 3 % 60
print(f"\nSUCCESS! Custom demo video saved:")
print(f"   {OUTPUT_PATH}")
print(f"   {len(image_paths)} images × 3s = {mins}m {secs}s total")

# Auto-play on Windows
if os.name == 'nt':
    os.startfile(OUTPUT_PATH)