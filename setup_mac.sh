#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
cd "$root/video-factory-app"
python="${VIDEO_FACTORY_PYTHON:-python3}"
for tool in "$python" ffmpeg npm; do
  if ! command -v "$tool" >/dev/null; then
    printf 'Missing prerequisite: %s\n' "$tool" >&2
    exit 1
  fi
done
if ! "$python" -c 'import tkinter' 2>/dev/null; then
  printf 'Install a Python build with Tk support.\n' >&2
  exit 1
fi
ffmpeg -hide_banner -filters 2>/dev/null | awk '/ subtitles / { found=1 } END { exit !found }' || {
  printf 'Install an FFmpeg build with the subtitles filter for captioned exports.\n' >&2
  exit 1
}
"$python" -m venv .venv-mac
.venv-mac/bin/python -m pip install -r requirements.txt
npm install --prefix tools hyperframes@0.9.104
app="$root/Video Factory.app/Contents"
mkdir -p "$app/MacOS"
cat > "$app/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>VideoFactory</string>
<key>CFBundleIdentifier</key><string>local.video-factory.desktop</string>
<key>CFBundleName</key><string>Video Factory</string>
<key>CFBundlePackageType</key><string>APPL</string>
</dict></plist>
PLIST
cat > "$app/MacOS/VideoFactory" <<'LAUNCHER'
#!/bin/bash
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
root="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$root/video-factory-app"
exec .venv-mac/bin/python -B -m factory.desktop
LAUNCHER
chmod +x "$app/MacOS/VideoFactory"
printf 'Ready: %s/Video Factory.app\n' "$root"
