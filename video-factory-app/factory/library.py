"""Find relevant local footage by matching narration to filenames and clip notes."""
from collections import Counter
import math
from pathlib import Path
import re

from .media import MediaError, ffmpeg, probe
from .util import sha256_json


EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
STOP = set("about after again also and are because before being both could from have into just like make more most only over than that them then there these they this those through very want were what when where which while will with would your".split())


def tokens(text):
    return {word.rstrip("s") for word in re.findall(r"[a-z]{3,}", text.casefold()) if word not in STOP}


def scan(folder):
    if not folder:
        return []
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise ValueError(f"Video library folder is unavailable: {root}")
    return [(p, p.with_suffix(".txt")) for p in sorted(root.rglob("*"))
            if p.is_file() and p.suffix.lower() in EXTENSIONS]


def fingerprint(folder):
    return [[str(path), path.stat().st_size, path.stat().st_mtime_ns,
             notes.stat().st_mtime_ns if notes.is_file() else None] for path, notes in scan(folder)]


class FootageLibrary:
    def __init__(self, folder, project):
        self.project = project
        self.root = Path(folder).expanduser()
        self.clips = {}
        for path, notes in scan(folder):
            detail = notes.read_text(encoding="utf-8", errors="replace")[:12000] if notes.is_file() else ""
            self.clips[path] = tokens(f"{path.relative_to(self.root).with_suffix('')} {detail}")
        self.frequency = Counter(token for words in self.clips.values() for token in words)
        self.durations = {}
        self.used = set()

    def match(self, scene, width, height, fps):
        query = tokens(scene["text"])
        candidates = []
        for path, terms in self.clips.items():
            overlap = query & terms
            if not overlap:
                continue
            score = sum(1 + math.log((1 + len(self.clips)) / (1 + self.frequency[word])) for word in overlap)
            candidates.append((score * (0.65 if path in self.used else 1), path, sorted(overlap)))
        for _, path, matched in sorted(candidates, key=lambda item: (-item[0], str(item[1]))):
            if path not in self.durations:
                try:
                    metadata = probe(path)
                    self.durations[path] = metadata["duration_s"] if metadata["has_video"] else 0
                except MediaError:
                    self.durations[path] = 0
            duration = scene["frames"] / fps
            if self.durations[path] < duration:
                continue
            stat = path.stat()
            key = sha256_json([str(path), stat.st_size, stat.st_mtime_ns, width, height, fps, scene["frames"]])[:20]
            output = self.project / "assets" / "library" / f"{key}.mp4"
            if not output.is_file():
                output.parent.mkdir(parents=True, exist_ok=True)
                draft = output.with_suffix(".part.mp4")
                try:
                    ffmpeg(["-i", str(path), "-map", "0:v:0", "-an", "-sn", "-dn",
                            "-vf", f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},fps={fps},setsar=1",
                            "-frames:v", str(scene["frames"]), "-c:v", "libx264", "-preset", "veryfast",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(draft)])
                    draft.replace(output)
                except MediaError:
                    if draft.exists():
                        draft.unlink()
                    continue
            self.used.add(path)
            return {"kind": "video", "path": output.relative_to(self.project).as_posix(),
                    "status": "generated", "provider": "library", "fixture": False,
                    "source": path.relative_to(self.root).as_posix(), "matched_words": matched}
        return None
