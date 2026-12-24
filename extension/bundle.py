"""Portable local server sources and both browser builds, without personal data."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

root = Path(__file__).resolve().parent
output = root / "dist/Speaker-Live.zip"
TOP = "Speaker-Live/"
WINDOWS = '@echo off\r\ncall "%~dp0extension\\Start.bat" %*\r\n'
MAC = '#!/bin/bash\nexec "$(dirname "$0")/extension/Start.command" "$@"\n'


def program(out, name, text):
    """Keep the executable bit, whatever system the archive is built on."""
    info = ZipInfo(TOP + name, (2026, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100755 << 16
    info.compress_type = ZIP_DEFLATED
    out.writestr(info, text)


with ZipFile(output, "w", ZIP_DEFLATED) as out:
    program(out, "Start-Windows.bat", WINDOWS)
    program(out, "Start-Mac.command", MAC)
    for name in ("README.md", "README.ru.md"):
        text = (root / name).read_text(encoding="utf8")
        for folder in ("docs/", "vad/"):
            text = text.replace(f"]({folder}", f"](extension/{folder}")
            text = text.replace(f'src="{folder}', f'src="extension/{folder}')
        out.writestr(TOP + name, text)
        out.write(root / name, TOP + "extension/" + name)
    for path in sorted((root / "docs").glob("*.png")):
        out.write(path, TOP + "extension/docs/" + path.name)
    program(out, "extension/Start.command", (root / "Start.command").read_text(encoding="utf8"))
    for path in sorted((root / "speaker_engine").rglob("*.py")):
        out.write(path, TOP + "extension/" + path.relative_to(root).as_posix())
    out.write(root / "bundle.py", TOP + "extension/bundle.py")
    for name in [
        "LICENSE",
        "Makefile",
        "pyproject.toml",
        "uv.lock",
        "Start.bat",
        "server.py",
        "build.py",
        "benchmark.py",
        "test_extension.py",
        "test_cohere_cpu.py",
    ]:
        out.write(root / name, TOP + "extension/" + name)
    for name in ("gigaam.py", "gigaam-vad.onnx", "GigaAM-LICENSE"):
        out.write(root / "vad" / name, TOP + "extension/vad/" + name)
    for path in (root / "browser").iterdir():
        if path.suffix in (".html", ".js", ".css"):
            out.write(path, TOP + "extension/browser/" + path.name)
    for target in ("chromium", "firefox"):
        with ZipFile(root / "dist" / (target + ".zip")) as browser:
            for name in browser.namelist():
                out.writestr(TOP + "extension/dist/" + target + "/" + name, browser.read(name))
print(output)
