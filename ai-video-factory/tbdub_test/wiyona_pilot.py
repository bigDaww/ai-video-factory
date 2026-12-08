"""Generate the authorized Wiyona pilot avatar scenes with the existing TBDub runner."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import wave

from . import modal_tbdub as tbdub


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--host", required=True, type=Path)
    parser.add_argument("--approve-spend", action="store_true", required=True)
    parser.add_argument("--budget", type=float)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    host = args.host.resolve(strict=True)
    tbdub.GROUP = "wiyona-winter-pilot" if args.budget is None else f"production:{project.name}"
    tbdub.CAP_USD = 2.0 if args.budget is None else args.budget
    jobs = json.loads((project / "exports/avatar_jobs.json").read_text(encoding="utf-8"))["jobs"]
    output = project / "avatar_review"
    output.mkdir(exist_ok=True)
    host_sha = None
    if args.budget is not None:
        with host.open("rb") as f:
            host_sha = hashlib.file_digest(f, "sha256").hexdigest()
    for job in jobs:
        scene = job["scene_id"]
        path = output / f"{scene}.mp4"
        audio = project / job["audio_16k_wav"]
        identity = output / f"{scene}-inputs.json"
        key = {"host": host_sha, "audio": hashlib.sha256(audio.read_bytes()).hexdigest(), "commit": tbdub.COMMIT}
        replacement = project / job["replace_with"]
        if args.budget is not None and (path.is_file() or replacement.is_file()):
            if not identity.is_file() or json.loads(identity.read_text()) != key:
                raise RuntimeError(f"{scene}: existing avatar is from different or untracked inputs. Use a new project for changed host or narration.")
            if replacement.is_file():
                continue
        if path.is_file():
            print(f"{scene}: already generated")
            continue
        with wave.open(str(audio), "rb") as wav:
            tbdub.SECONDS = wav.getnframes() / wav.getframerate()
        print(f"{scene}: generating {tbdub.SECONDS:.3f} seconds")
        result = tbdub.cmd_run(host, audio, args.approve_spend, False, "ringmod70")
        if result is None:
            raise RuntimeError(f"{scene}: no completed benchmark report")
        clip, report = result
        temp = path.with_suffix(".part.mp4")
        shutil.copyfile(clip, temp)
        shutil.copyfile(report, path.with_suffix(".json"))
        if args.budget is not None:
            identity.write_text(json.dumps(key), encoding="utf-8")
        temp.replace(path)


if __name__ == "__main__":
    main()
