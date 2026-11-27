"""MEEGqc's preferences: how it shows what it did, never what it computes.

One small INI file per user, read by every command and by the GUI, so a
choice made in the GUI (GUI Settings) holds in the terminal too::

    [display]
    duration_format = compact

It is not part of the analysis settings (``settings.ini``) on purpose. The
settings file is the record of how results were computed: a copy is kept with
the results and every recording's summary keeps its SHA-256, so a dataset
report can say that recordings were computed with different settings. A
choice that changes no result, only the text of logs and of the GUI, must not
change that record. And one command can use several settings files (one per
dataset), while a preference has one value.

Where the file is: ``MEEGQC_SETTINGS_DIR/preferences.ini`` when that
variable is set (tests and scratch runs, beside the GUI's own stores), else
``preferences.ini`` in MEEGqc's folder of the user's configuration:
``~/Library/Application Support/MEEGqc`` on macOS, ``%APPDATA%\\MEEGqc`` on
Windows, ``$XDG_CONFIG_HOME/MEEGqc`` (``~/.config/MEEGqc``) elsewhere.

Qt-free: the calculation, the reports and their worker processes read it.
"""
from __future__ import annotations

import configparser
import os
import sys
from pathlib import Path
from typing import Mapping, Optional

#: The variable that moves every preference store into one folder (tests,
#: scratch runs). The GUI's own stores follow it too (settings_store.py).
SETTINGS_DIR_ENV = "MEEGQC_SETTINGS_DIR"
#: The file's name, in whichever folder holds it.
FILE_NAME = "preferences.ini"
#: MEEGqc's folder in the user's configuration folder.
FOLDER_NAME = "MEEGqc"


def preferences_path(platform_name: Optional[str] = None, environ: Optional[Mapping[str, str]] = None,
                     home: Optional[Path] = None) -> Path:
    """The preferences file of this user (it may not exist yet)."""
    environ = os.environ if environ is None else environ
    platform_name = platform_name or sys.platform
    home = Path.home() if home is None else Path(home)
    folder = (environ.get(SETTINGS_DIR_ENV) or "").strip()
    if folder:
        return Path(folder) / FILE_NAME
    if platform_name == "darwin":
        base = home / "Library" / "Application Support"
    elif platform_name == "win32":
        base = Path(environ.get("APPDATA") or home / "AppData" / "Roaming")
    else:
        base = Path(environ.get("XDG_CONFIG_HOME") or home / ".config")
    return base / FOLDER_NAME / FILE_NAME


def _parser(path: Path) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None)
    if path.is_file():
        try:
            with open(path, encoding="utf-8") as fh:
                parser.read_file(fh)
        except (configparser.Error, UnicodeDecodeError) as exc:
            raise ValueError(f"MEEGqc's preferences file {path} cannot be read ({exc}); "
                             f"correct it or delete it to go back to the defaults.") from None
    return parser


def read(section: str, key: str, path: Optional[Path] = None) -> Optional[str]:
    """The value of ``key`` in ``section``, stripped; None when it is not set
    (no file, no such section or key, or an empty value)."""
    parser = _parser(Path(path) if path is not None else preferences_path())
    value = parser.get(section, key, fallback=None)
    value = None if value is None else value.strip()
    return value or None


def write(section: str, key: str, value: str, path: Optional[Path] = None) -> Path:
    """Set ``key`` in ``section`` to ``value``, keeping everything else the
    file holds. Returns the file."""
    path = Path(path) if path is not None else preferences_path()
    parser = _parser(path)
    if not parser.has_section(section):
        parser.add_section(section)
    parser.set(section, key, str(value))
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w", encoding="utf-8", newline="\n") as fh:
        parser.write(fh)
    os.replace(partial, path)
    return path
