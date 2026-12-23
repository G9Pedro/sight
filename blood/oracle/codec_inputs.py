"""Writes the codec benchmark inputs into the directory given as the first argument.

Needs Pillow and an FFmpeg with libx264, libx265 and the native mpeg4 encoder.
"""
import os
import subprocess
import sys

from PIL import Image

out = sys.argv[1]
os.makedirs(out, exist_ok=True)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def still(size):
    path = os.path.join(out, "source.png")
    ffmpeg("-f", "lavfi", "-i", f"mandelbrot=size={size}:rate=1:start_scale=0.6,noise=alls=9:allf=u:all_seed=3",
           "-frames:v", "1", "-pix_fmt", "rgb24", path)
    return Image.open(path).convert("RGB")


big = still("4000x3000")
for name, size in (("1mp", (1280, 960)), ("3mp", (2000, 1500)), ("12mp", (4000, 3000))):
    img = big if size == big.size else big.resize(size, Image.LANCZOS)
    img.save(os.path.join(out, f"base-{name}.jpg"), quality=90, subsampling=2)
    img.save(os.path.join(out, f"prog-{name}.jpg"), quality=90, subsampling=2, progressive=True)
    img.save(os.path.join(out, f"rgb-{name}.png"))
mid = big.resize((2000, 1500), Image.LANCZOS)
mid.save(os.path.join(out, "full444-3mp.jpg"), quality=92, subsampling=0)
mid.save(os.path.join(out, "rst-3mp.jpg"), quality=90, subsampling=2, restart_marker_rows=1)
mid.convert("L").save(os.path.join(out, "gray-3mp.jpg"), quality=90)
mid.convert("RGBA").save(os.path.join(out, "rgba-3mp.png"))
os.remove(os.path.join(out, "source.png"))


def clip(name, size, frames, codec):
    ffmpeg("-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30,noise=alls=6:allf=t+u:all_seed=5",
           "-frames:v", str(frames), "-pix_fmt", "yuv420p", *codec, os.path.join(out, name))


x264 = ["-c:v", "libx264", "-preset", "medium", "-crf", "23", "-x264-params", "threads=1"]
x265 = ["-c:v", "libx265", "-preset", "medium", "-crf", "26",
        "-x265-params", "log-level=error:info=0:pools=1:frame-threads=1", "-tag:v", "hvc1"]
mpeg4 = ["-c:v", "mpeg4", "-q:v", "4", "-bf", "2", "-threads", "1"]
for height, size in ((720, "1280x720"), (1080, "1920x1080")):
    clip(f"avc-{height}p.mp4", size, 30, x264)
    clip(f"hevc-{height}p.mp4", size, 30, x265)
    clip(f"mpeg4-{height}p.mp4", size, 30, mpeg4)
