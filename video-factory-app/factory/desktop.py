"""Desktop front end for the local Video Factory."""
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from .config import APP_ROOT, Settings
from .profiles import list_profiles, load_profile
from .store import Store


NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Desktop:
    def __init__(self, root):
        self.root = root
        self.settings = Settings.load()
        self.store = Store(self.settings.db_path)
        self.python = Path(sys.executable).with_name("python.exe") if os.name == "nt" else Path(sys.executable)
        self.events = queue.SimpleQueue()
        self.running = False
        self.watchers = {}
        self.variables = {}
        self.run_buttons = []
        root.title("Video Factory")
        root.geometry("920x730")
        root.minsize(760, 590)
        ui = ttk.Style(root)
        ui.configure("Title.TLabel", font=("Segoe UI", 21, "bold"))
        ui.configure("Status.TLabel", font=("Segoe UI", 10))
        wrapper = ttk.Frame(root, padding=18)
        wrapper.pack(fill="both", expand=True)
        ttk.Label(wrapper, text="Video Factory", style="Title.TLabel").pack(anchor="w")
        self.tabs = ttk.Notebook(wrapper)
        self.tabs.pack(fill="x", pady=(12, 8))
        self.production_tab()
        self.channel_tab()
        self.status = tk.StringVar(value="Ready")
        ttk.Label(wrapper, textvariable=self.status, style="Status.TLabel").pack(anchor="w", pady=(4, 6))
        log_frame = ttk.Frame(wrapper)
        log_frame.pack(fill="both", expand=True)
        self.log = tk.Text(log_frame, height=12, wrap="word", state="disabled", font=("Consolas", 10))
        scroll = ttk.Scrollbar(log_frame, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.refresh()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)

    def var(self, name, default=""):
        self.variables[name] = tk.StringVar(value=default)
        return self.variables[name]

    def value(self, name):
        return self.variables[name].get().strip()

    def field(self, panel, row, label, name, default="", browse=None, secret=False):
        ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=4)
        var = self.var(name, default)
        ttk.Entry(panel, textvariable=var, show="*" if secret else "").grid(row=row, column=1, sticky="ew", pady=4)
        if browse:
            def pick():
                path = filedialog.askopenfilename(parent=self.root, filetypes=browse)
                if path:
                    var.set(path)
            ttk.Button(panel, text="Browse…", command=pick).grid(row=row, column=2, padx=(8, 0))

    def controls(self, panel, row, buttons, tracked=False):
        bar = ttk.Frame(panel)
        bar.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(8, 2))
        for label, callback in buttons:
            button = ttk.Button(bar, text=label, command=callback)
            button.pack(side="left", padx=(0, 7))
            if tracked:
                self.run_buttons.append(button)

    def production_tab(self):
        panel = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(panel, text="Produce video")
        panel.columnconfigure(1, weight=1)
        ttk.Label(panel, text="Channel").grid(row=0, column=0, sticky="w")
        self.channels = ttk.Combobox(panel, textvariable=self.var("channel"), state="readonly")
        self.channels.grid(row=0, column=1, sticky="ew")
        self.channels.bind("<<ComboboxSelected>>", self.refresh_projects)
        self.field(panel, 1, "Topic", "topic")
        self.field(panel, 2, "Script file (optional)", "script", browse=[("Scripts", "*.txt *.md"), ("All files", "*.*")])
        self.field(panel, 3, "Narration file (optional)", "voiceover", browse=[("Audio", "*.wav *.mp3 *.m4a *.flac"), ("All files", "*.*")])
        ttk.Label(panel, text="Saved project").grid(row=4, column=0, sticky="w", pady=4)
        self.projects = ttk.Combobox(panel, textvariable=self.var("project"), state="readonly")
        self.projects.grid(row=4, column=1, sticky="ew")
        ttk.Button(panel, text="Refresh", command=self.refresh).grid(row=4, column=2, padx=(8, 0))
        self.field(panel, 5, "Avatar spend cap (USD)", "budget", "2.00")
        flags = ttk.Frame(panel)
        flags.grid(row=6, column=1, sticky="w")
        self.accept_runtime = tk.BooleanVar()
        self.allow_placeholders = tk.BooleanVar()
        ttk.Checkbutton(flags, text="Use measured narration length", variable=self.accept_runtime).pack(side="left")
        ttk.Checkbutton(flags, text="Allow placeholders in export", variable=self.allow_placeholders).pack(side="left", padx=8)
        self.controls(panel, 7, [("Start new video", lambda: self.produce(new=True)),
                                 ("Generate avatars", lambda: self.produce(paid=True)),
                                 ("Resume / export", self.produce)], tracked=True)
        self.controls(panel, 8, [("B-roll image folder", lambda: self.open_file("broll_images", True)),
                                 ("Image cue sheet", lambda: self.open_file("broll_images/image-cues.csv")),
                                 ("Open Studio", self.studio), ("Play exported video", self.play)])
        self.controls(panel, 9, [("Manual avatar folder", lambda: self.open_file("replacements", True)),
                                 ("Avatar scene list", lambda: self.open_file("exports/avatar_jobs.json"))])
        self.controls(panel, 10, [("Queue voiceovers", self.queue_voiceovers),
                                  ("Save selected project’s voiceover", lambda: self.produce(voice_only=True)),
                                  ("Play saved voiceover", lambda: self.open_file("audio/voiceover.wav"))], tracked=True)
        self.controls(panel, 11, [("Build CapCut folder", self.build_capcut),
                                 ("Open CapCut folder", lambda: self.open_file("exports/capcut"))], tracked=True)

    def build_capcut(self):
        pid = self.value("project")
        if not pid:
            messagebox.showinfo("CapCut", "Select a saved project first.", parent=self.root)
            return
        self.start([[str(self.python), "-u", "-B", "-m", "factory", "capcut", "--project", pid]],
                   "Building CapCut media")

    def queue_voiceovers(self):
        channel = self.value("channel")
        if not channel:
            messagebox.showinfo("Queue voiceovers", "Choose a channel first.", parent=self.root)
            return
        dialog = tk.Toplevel(self.root)
        dialog.title(f"Queue voiceovers for {channel}")
        dialog.transient(self.root)
        frame = ttk.Frame(dialog, padding=14)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Paste one video title per line.").pack(anchor="w", pady=(0, 8))
        titles = tk.Text(frame, width=66, height=12, wrap="word")
        titles.pack(fill="both", expand=True)
        titles.focus_set()

        def submit():
            entries = [line.strip() for line in titles.get("1.0", "end").splitlines() if line.strip()]
            if not entries:
                messagebox.showinfo("Queue voiceovers", "Enter at least one video title.", parent=dialog)
                return
            args = ["voice-queue", "--channel", channel]
            for title in entries:
                args += ["--topic", title]
            dialog.destroy()
            self.start([[str(self.python), "-u", "-B", "-m", "factory", *args]], "Saving scripts and voiceovers")

        ttk.Button(frame, text="Generate and save voiceovers", command=submit).pack(anchor="e", pady=(8, 0))

    def channel_tab(self):
        panel = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(panel, text="Channels & avatars")
        panel.columnconfigure(1, weight=1)
        self.field(panel, 0, "Channel ID", "edit_id")
        self.field(panel, 1, "Display name", "name")
        self.field(panel, 2, "Instructions for new channel", "instructions",
                   browse=[("Instructions", "*.txt *.md"), ("All files", "*.*")])
        self.field(panel, 3, "Host reference video", "video",
                   browse=[("Video", "*.mp4 *.mov *.mkv *.webm *.m4v"), ("All files", "*.*")])
        self.field(panel, 4, "HeyGen voice ID", "voice")
        self.field(panel, 5, "Script model (optional)", "model")
        self.field(panel, 6, "Script API base URL", "base", "https://api.openai.com/v1")
        self.field(panel, 7, "Provider API key (optional)", "key", secret=True)
        self.field(panel, 8, "Voice speed (optional)", "speed")
        ttk.Label(panel, text="Script provider").grid(row=9, column=0, sticky="w", pady=4)
        provider_picker = ttk.Combobox(panel, textvariable=self.var("script_provider", "Manual script"), state="readonly",
                                       values=("Manual script", "Kiro", "OpenAI-compatible"))
        provider_picker.grid(row=9, column=1, sticky="ew")
        provider_picker.bind("<<ComboboxSelected>>", self.choose_script_provider)
        self.field(panel, 10, "Video library folder", "library")
        ttk.Button(panel, text="Browse…", command=self.choose_library).grid(row=10, column=2, padx=(8, 0))
        self.field(panel, 11, "HeyGen API key (optional)", "heygen_key", secret=True)
        self.controls(panel, 12, [("Load selected channel", self.load_channel), ("Save channel", self.save_channel)], tracked=True)

    def choose_library(self):
        directory = filedialog.askdirectory(parent=self.root, mustexist=True)
        if directory:
            self.variables["library"].set(directory)

    def refresh(self):
        channels = list_profiles(self.settings.channels_dir)
        self.channels["values"] = channels
        if self.value("channel") not in channels and channels:
            self.variables["channel"].set("wiyona" if "wiyona" in channels else channels[0])
        self.refresh_projects()

    def refresh_projects(self, _event=None):
        channel = self.value("channel")
        projects = [row["id"] for row in reversed(self.store.list_projects(channel_id=channel))] if channel else []
        self.projects["values"] = projects
        if self.value("project") not in projects:
            self.variables["project"].set(projects[0] if projects else "")

    def project_path(self):
        pid = self.value("project")
        if not pid:
            raise ValueError("Select a saved project.")
        return Path(self.store.get_project(pid)["dir"]).resolve()

    def open_file(self, relative, create=False):
        try:
            path = self.project_path() / relative
            if create:
                path.mkdir(exist_ok=True)
            if not path.exists():
                raise ValueError("This file is ready after the relevant production stage completes.")
            if os.name == "nt":
                os.startfile(path)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
        except (ValueError, OSError, KeyError) as exc:
            messagebox.showinfo("Video Factory", str(exc), parent=self.root)

    def play(self):
        self.open_file(f"exports/{self.value('project')}.mp4")

    def produce(self, new=False, paid=False, voice_only=False):
        if new:
            if not self.value("channel") or not self.value("topic"):
                messagebox.showinfo("Start video", "Choose a channel and enter a topic.", parent=self.root)
                return
            args = ["produce", "--channel", self.value("channel"), "--topic", self.value("topic")]
        else:
            if not self.value("project"):
                messagebox.showinfo("Resume video", "Select a saved project.", parent=self.root)
                return
            args = ["produce", "--project", self.value("project")]
        for name in ("script", "voiceover"):
            if self.value(name):
                args += [f"--{name}", self.value(name)]
        if self.accept_runtime.get():
            args.append("--accept-runtime")
        if self.allow_placeholders.get():
            args.append("--allow-placeholders")
        if voice_only:
            args.append("--voice-only")
        if paid:
            profile = load_profile(self.settings.channels_dir, self.store.get_project(self.value("project"))["channel_id"])
            if profile.video_library or sys.platform == "darwin":
                messagebox.showinfo("Video library", "Use Start new video or Resume / export for library footage.",
                                    parent=self.root)
                return
            try:
                amount = float(self.value("budget"))
                if not 0 < amount < float("inf"):
                    raise ValueError
            except ValueError:
                messagebox.showerror("Avatar budget", "Enter a positive dollar amount.", parent=self.root)
                return
            if not messagebox.askyesno("Authorize Modal", f"Allow up to ${amount:.2f} in avatar compute for this project?",
                                       parent=self.root):
                return
            args += ["--approve-spend", str(amount)]
        self.start([[str(self.python), "-u", "-B", "-m", "factory", *args]], "Running production")

    def load_channel(self):
        cid = self.value("channel")
        if not cid:
            return
        profile = load_profile(self.settings.channels_dir, cid)
        self.variables["instructions"].set("")
        self.variables["key"].set("")
        self.variables["heygen_key"].set("")
        provider = {"manual": "Manual script", "kiro_cli": "Kiro", "openai_compatible": "OpenAI-compatible"}
        values = {"edit_id": cid, "name": profile.name, "video": next(iter(profile.host.reference_videos), ""),
                  "voice": profile.voice_id, "model": profile.script.llm.model,
                  "base": profile.script.llm.base_url or "https://api.openai.com/v1", "speed": profile.script.speed or "",
                  "script_provider": provider[profile.script.llm.provider], "library": profile.video_library}
        for key, value in values.items():
            self.variables[key].set(value)

    def choose_script_provider(self, _event):
        choice = self.value("script_provider")
        if choice == "Kiro":
            self.variables["model"].set("claude-opus-5.5")
        elif self.value("model") == "claude-opus-5.5":
            self.variables["model"].set("")
        self.variables["key"].set("")

    def save_channel(self):
        cid = self.value("edit_id")
        library = self.value("library")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", cid) or not self.value("voice"):
            messagebox.showinfo("Channel setup", "Enter a lowercase channel ID and the HeyGen voice ID.",
                                parent=self.root)
            return
        video = Path(self.value("video"))
        if library and not Path(library).is_dir():
            messagebox.showerror("Channel setup", "Choose an existing video library folder.", parent=self.root)
            return
        if self.value("video") and not library and not video.is_file():
            messagebox.showerror("Channel setup", "Choose an existing host reference video.", parent=self.root)
            return
        base = [str(self.python), "-u", "-B", "-m", "factory"]
        commands = []
        if cid not in list_profiles(self.settings.channels_dir):
            if not Path(self.value("instructions")).is_file():
                messagebox.showinfo("Channel setup", "Choose an instructions file for the new channel.", parent=self.root)
                return
            commands.append([*base, "channel", "new", "--id", cid, "--name", self.value("name") or cid,
                             "--instructions-file", self.value("instructions"), "--voice", self.value("voice"),
                             "--minutes", "12", "--wpm", "160", "--image", "none"])
        args = [*base, "avatar", "--channel", cid, "--voice", self.value("voice"), "--heygen", "--library", library]
        if not library and self.value("video"):
            args += ["--video", str(video)]
        if self.value("name"):
            args += ["--host-name", self.value("name")]
        if self.value("speed"):
            args += ["--speed", self.value("speed")]
        provider = {"Manual script": "manual", "Kiro": "kiro_cli", "OpenAI-compatible": "openai_compatible"}[
            self.value("script_provider")]
        if provider == "openai_compatible" and not self.value("model"):
            messagebox.showinfo("Script model", "Enter the model ID from your script provider.", parent=self.root)
            return
        args += ["--script-provider", provider]
        if self.value("model") and provider != "manual":
            args += ["--llm-model", self.value("model"), "--llm-base-url", self.value("base")]
        keys = {"HEYGEN_API_KEY": self.value("heygen_key")}
        if provider != "manual":
            keys["KIRO_API_KEY" if provider == "kiro_cli" else "LLM_API_KEY"] = self.value("key")
        for key_name, key_value in keys.items():
            if not key_value:
                continue
            from dotenv import set_key
            path = APP_ROOT / ".env"
            path.touch(exist_ok=True)
            if not set_key(str(path), key_name, key_value)[0]:
                messagebox.showerror("Script provider", "Could not save the API key locally.", parent=self.root)
                return
            os.environ[key_name] = key_value
        self.variables["key"].set("")
        self.variables["heygen_key"].set("")
        commands.append(args)
        self.start(commands, "Saving channel", select_channel=cid)

    def studio(self):
        try:
            path = self.project_path()
            if not (path / "index.html").is_file():
                raise ValueError("Run production to build the timeline first.")
            node = shutil.which("node")
            cli = APP_ROOT / "tools/node_modules/hyperframes/bin/hyperframes.mjs"
            if not node or not cli.is_file():
                raise ValueError("HyperFrames Studio is not installed in this workspace.")
            if path not in self.watchers or self.watchers[path].poll() is not None:
                self.watchers[path] = subprocess.Popen(
                    [str(self.python), "-B", "-m", "factory.studio", str(path), "--watch"],
                    cwd=APP_ROOT, creationflags=NO_WINDOW, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.start([[node, str(cli), "preview", str(path), "--background", "--no-open"]], "Opening Studio", studio=True)
        except (ValueError, OSError, KeyError) as exc:
            messagebox.showinfo("HyperFrames Studio", str(exc), parent=self.root)

    def start(self, commands, status, studio=False, select_channel=None):
        if self.running and not studio:
            self.status.set("A job is already running")
            return
        if not studio:
            self.running = True
            self.status.set(status)
            for button in self.run_buttons:
                button.state(["disabled"])

        def work():
            code = 1
            try:
                env = dict(os.environ, PYTHONIOENCODING="utf-8", HYPERFRAMES_TELEMETRY_DISABLED="1")
                for command in commands:
                    with subprocess.Popen(command, cwd=APP_ROOT, env=env, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                          creationflags=NO_WINDOW) as process:
                        for line in process.stdout:
                            self.events.put(("log", line))
                            if line.startswith("Project: "):
                                self.events.put(("project", line[9:].strip()))
                            if studio and "Studio" in line:
                                url = re.search(r"http://(?:localhost|127\.0\.0\.1):\d+/[^\s\x1b]*", line)
                                if url:
                                    self.events.put(("browser", url.group()))
                        code = process.wait()
                        if code:
                            break
            except OSError as exc:
                self.events.put(("log", f"{exc}\n"))
            finally:
                if code == 0 and select_channel:
                    self.events.put(("channel", select_channel))
                self.events.put(("studio_done" if studio else "done", code))

        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        while not self.events.empty():
            event, value = self.events.get()
            if event == "log":
                self.log.configure(state="normal")
                self.log.insert("end", value)
                self.log.see("end")
                self.log.configure(state="disabled")
            elif event == "project":
                self.refresh()
                self.variables["project"].set(value)
            elif event == "channel":
                self.variables["channel"].set(value)
                self.refresh()
            elif event == "browser":
                webbrowser.open(value)
            elif event == "studio_done" and value:
                messagebox.showinfo("HyperFrames Studio", "Studio could not start. See the activity log.",
                                    parent=self.root)
            elif event == "done":
                self.running = False
                self.refresh()
                self.status.set("Ready. See the activity log for results." if value == 0 else "Stopped. See the activity log.")
                for button in self.run_buttons:
                    button.state(["!disabled"])
        self.root.after(100, self.poll)

    def close(self):
        if self.running:
            messagebox.showinfo("Video Factory", "Keep this window open while a job is running.", parent=self.root)
            return
        for process in self.watchers.values():
            if process.poll() is None:
                process.terminate()
        self.root.destroy()


def main():
    root = tk.Tk()
    Desktop(root)
    root.mainloop()


if __name__ == "__main__":
    main()
