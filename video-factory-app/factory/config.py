"""Paths and settings. Importing this module makes the sibling `vf` package importable."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

APP_ROOT = Path(__file__).resolve().parent.parent
VF_ROOT = Path(os.environ.get("VF_ROOT") or APP_ROOT.parent / "voiceover-factory").resolve()
if (VF_ROOT / "vf").is_dir() and str(VF_ROOT) not in sys.path:
    sys.path.insert(0, str(VF_ROOT))  # use vf as a library without copying or packaging it


@dataclass
class Settings:
    data_dir: Path

    @property
    def db_path(self) -> Path:
        return self.data_dir / "factory.db"

    @property
    def channels_dir(self) -> Path:
        return self.data_dir / "channels"

    @property
    def projects_dir(self) -> Path:
        return self.data_dir / "projects"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def vf_data_dir(self) -> Path:
        """Private vf database and logs used for narration (segment resume), separate from vf's own data."""
        return self.data_dir / "vf"

    @classmethod
    def load(cls, data_dir: Path | None = None) -> "Settings":
        load_dotenv(APP_ROOT / ".env", override=False)
        d = Path(data_dir or os.environ.get("FACTORY_DATA_DIR") or APP_ROOT / "data").resolve()
        s = cls(d)
        for p in (s.data_dir, s.channels_dir, s.projects_dir, s.cache_dir):
            p.mkdir(parents=True, exist_ok=True)
        return s
