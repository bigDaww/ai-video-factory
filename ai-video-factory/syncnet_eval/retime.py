"""Apply a smooth, piecewise linear video timing correction at 25 fps."""
import argparse
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("anchors", nargs="+", help="Time in seconds and video advance in frames, e.g. 1:2")
    args = parser.parse_args()
    import cv2
    import numpy as np

    anchors = sorted(tuple(map(float, item.split(":"))) for item in args.anchors)
    times, shifts = np.array(anchors).T
    if not np.isfinite(anchors).all() or np.any(np.diff(times) <= 0) or np.any(np.diff(times * 25 + shifts) < 0):
        parser.error("anchors must be finite and map to monotonically increasing source time")
    capture = cv2.VideoCapture(str(args.source))
    try:
        if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS) - 25) > 0.001:
            parser.error("source must be a readable 25 fps video")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = np.arange(count)
        indices = np.clip(np.rint(frames + np.interp(frames / 25, times, shifts)), 0, count - 1).astype(int)
        command = ["ffmpeg", "-n", "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
                   "-video_size", f"{width}x{height}", "-framerate", "25", "-i", "pipe:0",
                   "-i", str(args.source), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264",
                   "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(args.output)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            current = -1
            for index in indices:
                while current < index:
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError(f"Could not decode source frame {current + 1}")
                    current += 1
                encoder.stdin.write(frame.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise subprocess.CalledProcessError(encoder.returncode, command)
    finally:
        capture.release()


if __name__ == "__main__":
    main()
