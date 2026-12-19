"""A viewer clip from a section of a YouTube video (or any page yt-dlp knows): download, poses, link back.

    uv run python scripts/fetch_youtube.py URL START END NAME [--people 1] [--names a,b]

START / END are times in the source video: seconds (317.6) or m:ss / h:mm:ss (5:17.6). Only that section is
downloaded (yt-dlp cuts it with ffmpeg, re-encoded at CRF 12 so the cut is frame-exact) into
.cache/videos/src/NAME.section.mp4 with its sound; the sound is also kept as .cache/videos/NAME.m4a. Then
scripts/prepare_video.py finds the poses and writes NAME.mp4 / NAME.npz, whose info holds the source link, the
section and the video's title and channel, so the viewer can open the original at the same moment.
The viewer's "Add clip" folder runs this script. Needs node (YouTube's player script); yt-dlp runs through uvx.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, ".cache/videos")
MAX_SECONDS = 180.0                     # poses take ~0.5 s per frame: 3 min of 30 fps video is ~45 min


def parse_time(s: str) -> float:
    """'317.6', '5:17.6', '1:05:17' or '5m17.6s' -> seconds."""
    s = str(s).strip().lower().replace(",", ".")
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d*)?)s)?", s)
    if s and m and any(m.groups()):
        h, mi, se = (float(g) if g else 0.0 for g in m.groups())
        return h * 3600 + mi * 60 + se
    parts = s.split(":")
    if not 1 <= len(parts) <= 3 or not all(re.fullmatch(r"\d+(?:\.\d*)?", p) for p in parts):
        raise ValueError(f"not a time: {s!r} (use seconds, m:ss or h:mm:ss)")
    t = 0.0
    for p in parts:
        t = t * 60 + float(p)
    return t


def valid_name(name: str) -> bool:
    return bool(name) and all(c.isalnum() or c in "-_" for c in name)


def run(cmd: list[str]):
    print("$", " ".join(cmd[:3]), "…", flush=True)
    r = subprocess.run(cmd)
    if r.returncode:
        sys.exit(f"{cmd[0]} failed (exit {r.returncode})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("start")
    ap.add_argument("end")
    ap.add_argument("name")
    ap.add_argument("--people", type=int, default=1, help="how many main people to follow (1 or 2)")
    ap.add_argument("--names", default=None, help="comma-separated names, left to right")
    ap.add_argument("--force", action="store_true", help="replace a clip of the same name")
    a = ap.parse_args()

    start, end = parse_time(a.start), parse_time(a.end)
    if not end > start:
        sys.exit("the end must come after the start")
    if end - start > MAX_SECONDS:
        sys.exit(f"{end - start:.0f} s is too long: at most {MAX_SECONDS:.0f} s per clip")
    if not valid_name(a.name):
        sys.exit("name: letters, digits, - and _ only")
    base = os.path.join(OUT, a.name)
    if os.path.exists(base + ".npz") and not a.force:
        sys.exit(f"a clip named {a.name} exists already")

    os.makedirs(os.path.join(OUT, "src"), exist_ok=True)
    src = os.path.join(OUT, "src", a.name + ".section.mp4")
    meta_path = os.path.join(OUT, "src", a.name + ".section.json")
    for p in (src, meta_path):
        if os.path.exists(p):
            os.remove(p)
    import imageio_ffmpeg                  # ffmpeg bundled with imageio-ffmpeg: no system ffmpeg needed
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    print(f"downloading {start:.2f}–{end:.2f} s", flush=True)
    run(["uvx", "yt-dlp", "--ffmpeg-location", ffmpeg, "--js-runtimes", "node", "--remote-components", "ejs:github", "--no-playlist",
         "-f", "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/b",
         "--download-sections", f"*{start:.3f}-{end:.3f}", "--force-keyframes-at-cuts",
         "--downloader-args", "ffmpeg_o:-c:v libx264 -crf 12 -preset fast -pix_fmt yuv420p -c:a aac -b:a 192k",
         "--merge-output-format", "mp4", "--newline", "--no-simulate",
         "--print-to-file", "%(.{id,title,channel,uploader,webpage_url,duration,license,extractor})j", meta_path,
         "-o", src, a.url])
    if not os.path.exists(src):
        sys.exit("yt-dlp wrote no video")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}

    # the sound, played and exported through the viewer's band filter (the clip's video plays muted)
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", src, "-vn", "-c:a", "copy", base + ".m4a"])

    url = meta.get("webpage_url") or a.url
    link = dict(url=url, video_id=meta.get("id"), site=meta.get("extractor"), title=meta.get("title"),
                channel=meta.get("channel") or meta.get("uploader"), offset_s=round(start, 3))
    credit = (f"{meta.get('extractor', 'web')} {meta.get('id', url)} ({meta.get('title', '')}, "
              f"{meta.get('channel') or meta.get('uploader') or ''}), {start:.2f}-{end:.2f} s; "
              f"licence: {meta.get('license') or 'standard YouTube licence, class use only'}")
    cmd = [sys.executable, "-u", os.path.join(ROOT, "scripts/prepare_video.py"), src, a.name,
           "--people", str(a.people), "--link", json.dumps(link), "--credit", credit]
    if a.names:
        cmd += ["--names", a.names]
    run(cmd)
    print(f"ready: {a.name}", flush=True)


if __name__ == "__main__":
    main()
