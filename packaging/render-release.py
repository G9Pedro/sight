import re
import tomllib
from pathlib import Path

package = tomllib.loads(Path("Cargo.toml").read_text(encoding="utf-8"))["package"]
version = package["version"]
base = f'{package["repository"]}/releases/download/v{version}/'
sums = {}
for line in Path("release-assets/SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
    digest, name = line.split()
    if not re.fullmatch("[a-f0-9]{64}", digest) or digest == "0" * 64 or name in sums:
        raise SystemExit(f"Invalid or duplicate checksum for {name}")
    if not name.startswith("sight-cli-"):
        sums[name] = digest


def render(match):
    url = match.group(1)
    url = url.replace("#{version}", version)
    if not url.startswith(base):
        raise SystemExit(f"Wrong release URL: {url}")
    archive = url[len(base):]
    if archive not in sums:
        raise SystemExit(f"Missing or reused checksum for {archive}")
    return match.group(0).replace("0" * 64, sums.pop(archive))


formula = Path("Formula/sight.rb").read_text(encoding="utf-8")
winget = Path("packaging/winget/sight.yaml").read_text(encoding="utf-8")
formula, count = re.subn(r'url "([^"]+)"\s+sha256 "0{64}"', render, formula)
if count != 4:
    raise SystemExit("Expected four Homebrew archives")
winget, count = re.subn(r"InstallerUrl: (\S+)\s+InstallerSha256: 0{64}", render, winget)
if count != 1 or sums:
    raise SystemExit("Expected one Windows archive and no unused checksums")

out = Path("rendered")
out.mkdir(exist_ok=True)
(out / "sight.rb").write_text(formula, encoding="utf-8")
(out / "sight.yaml").write_text(winget, encoding="utf-8")
