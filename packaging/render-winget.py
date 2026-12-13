import hashlib
import re
import tomllib
from pathlib import Path

package = tomllib.loads(Path("Cargo.toml").read_text(encoding="utf-8"))["package"]
archive = Path("release-assets") / f'{package["name"]}-x86_64-pc-windows-msvc.zip'
url = f'{package["repository"]}/releases/download/v{package["version"]}/{archive.name}'
digest = hashlib.sha256(archive.read_bytes()).hexdigest()

winget = Path("packaging/winget/sight.yaml").read_text(encoding="utf-8")
winget, count = re.subn(
    rf"(InstallerUrl: {re.escape(url)}\s+InstallerSha256: )0{{64}}", rf"\g<1>{digest}", winget
)
if count != 1:
    raise SystemExit(f"Expected one installer at {url}")

out = Path("rendered")
out.mkdir(exist_ok=True)
(out / "sight.yaml").write_text(winget, encoding="utf-8")
