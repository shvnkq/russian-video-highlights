# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["imageio-ffmpeg==0.8.2"]
# ///
"""Download the public source recordings and prepare the four experiment clips."""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from imageio_ffmpeg import get_ffmpeg_exe


ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "data" / "sources.json"
OUT = ROOT / "annotation" / "video"


def prepare_clip(source):
    video_id = source["id"]
    target = OUT / f"{video_id}.mp4"
    if target.exists():
        print(f"{video_id}: using {target.name}", flush=True)
        return
    with TemporaryDirectory(prefix=f"prepare-{video_id}-", dir=OUT) as directory:
        downloaded = Path(directory) / "source"
        prepared = Path(directory) / "clip.mp4"
        request = Request(source["download"], headers={
            "User-Agent": "RussianVideoHighlights/1.0 (https://github.com/shvnkq/russian-video-highlights)"
        })
        try:
            with urlopen(request, timeout=60) as response, downloaded.open("wb") as file:
                shutil.copyfileobj(response, file)
        except OSError as error:
            raise OSError(f"{video_id}: could not download video. Source page: {source['source']}") from error
        subprocess.run(
            [get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-ss", str(source["offset"]),
             "-i", str(downloaded), "-t", str(source["duration"]), "-map", "0:v:0", "-map", "0:a:0",
             "-vf", "scale=-2:360", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
             "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(prepared)],
            check=True,
        )
        prepared.replace(target)
    print(f"{video_id}: saved {target.name}", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    # Request files one at a time to keep load on the source server low.
    for source in sources:
        prepare_clip(source)


if __name__ == "__main__":
    main()
