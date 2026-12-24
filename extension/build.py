import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent


def build():
    for target in ("chromium", "firefox"):
        folder = ROOT / "dist" / target
        folder.mkdir(parents=True, exist_ok=True)
        manifest = {
            "manifest_version": 3,
            "name": "Speaker · Live",
            "version": "0.1.0",
            "permissions": ["activeTab", "scripting", "storage"],
            "host_permissions": ["http://127.0.0.1/*"],
            "optional_host_permissions": ["http://*/*", "https://*/*"],
            "action": {"default_popup": "popup.html"},
            "background": {"service_worker": "background.js"},
        }
        if target == "firefox":
            manifest["background"] = {"scripts": ["background.js"]}
            manifest["browser_specific_settings"] = {"gecko": {"id": "live@speaker.local"}}
        files = {"manifest.json": json.dumps(manifest, indent=2)}
        for src in (ROOT / "browser").iterdir():
            if src.suffix in (".html", ".js", ".css"):
                files[src.name] = src.read_text(encoding="utf8")
        player = files.pop("captions.js") + files.pop("ahead.js") + files["player.js"]
        files["player.js"] = "(() => {\n" + player + "\n})();"
        with ZipFile(folder.with_suffix(".zip"), "w", ZIP_DEFLATED) as archive:
            for name, content in files.items():
                (folder / name).write_text(content, encoding="utf8")
                archive.writestr(name, content)
        print(folder)


if __name__ == "__main__":
    build()
