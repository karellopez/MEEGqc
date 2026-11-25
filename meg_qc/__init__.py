from importlib.metadata import PackageNotFoundError, version


def _version() -> str:
    """The installed MEEGqc's version: what the GUI, the reports, the logs and
    every dataset_description.json show. A source checkout without package
    metadata reads the version its pyproject.toml declares; never a number
    written here, which goes stale."""
    try:
        return version("meg_qc")
    except PackageNotFoundError:
        import re
        from pathlib import Path

        pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
        try:
            found = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"))
        except OSError:
            found = None
        return found.group(1) if found else "unknown"


__version__ = _version()
