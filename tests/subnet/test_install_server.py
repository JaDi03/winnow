from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None, reason="install-server.sh runs on Linux"
)

# sudo writes under FAKE_ROOT instead of /etc and logs every command it gets
FAKE_SUDO = """#!/usr/bin/env bash
args=()
for a in "$@"; do args+=("${a//\\/etc\\//$FAKE_ROOT/etc/}"); done
echo "${args[*]}" >> "$FAKE_ROOT/sudo.log"
case "$1" in tee|install) exec "${args[@]}" ;; esac
"""
ENV = "NETUID=831\nHOST=127.0.0.1\nLISTEN_PORT_OFFSET=10000\nMINER_WALLET=miners\n"


def _install(tmp_path: Path, external_ip: str) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run install-server.sh from a copy of the repo, with every system command faked."""
    repo, root, fake_bin = tmp_path / "repo", tmp_path / "root", tmp_path / "bin"
    shutil.copytree(ROOT / "deploy", repo / "deploy")
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/install-server.sh", repo / "scripts/install-server.sh")
    (repo / ".env").write_text(f"{ENV}EXTERNAL_IP={external_ip}\n", encoding="utf-8")
    (repo / "data/sn13").mkdir(parents=True)
    (repo / "data/sn13/manifest.json").write_text("{}", encoding="utf-8")
    for folder in ("etc/systemd/system", "etc/nginx/conf.d"):
        (root / folder).mkdir(parents=True)
    fake_bin.mkdir()
    (fake_bin / "sudo").write_text(FAKE_SUDO, encoding="utf-8")
    (fake_bin / "uv").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (fake_bin / "hostname").write_text(
        "#!/usr/bin/env bash\necho '172.31.5.9 198.51.100.7 fd00::9 172.31.5.9 '\n",
        encoding="utf-8",
    )
    for script in fake_bin.iterdir():
        script.chmod(0o755)
    done = subprocess.run(  # noqa: S603 - our own script
        ["bash", str(repo / "scripts/install-server.sh")],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
        env={**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}", "FAKE_ROOT": str(root)},
    )
    return done, root


def test_the_servers_own_addresses_are_written_for_both_caps(tmp_path: Path) -> None:
    done, root = _install(tmp_path, "203.0.113.4")
    assert done.returncode == 0, done.stderr
    own = ["127.0.0.1", "172.31.5.9", "198.51.100.7", "203.0.113.4"]
    nginx_map = (root / "etc/nginx/winnow-self.map").read_text(encoding="utf-8")
    assert nginx_map.splitlines() == [f"{address} 1;" for address in own]
    nft_set = (root / "etc/winnow/self.nft").read_text(encoding="utf-8")
    assert nft_set == "define WINNOW_SELF = { " + ",".join(own) + " }\n"
    assert (root / "etc/winnow/winnow.nft").read_bytes() == (
        ROOT / "deploy/nftables/winnow.nft"
    ).read_bytes()


def test_the_connection_cap_is_loaded_before_nginx_starts(tmp_path: Path) -> None:
    done, root = _install(tmp_path, "203.0.113.4")
    assert done.returncode == 0, done.stderr
    log = (root / "sudo.log").read_text(encoding="utf-8").splitlines()
    checked = log.index(f"nft -c -f {root}/etc/winnow/winnow.nft")
    loaded = log.index("systemctl restart winnow-firewall.service")
    assert checked < loaded < log.index("systemctl reload-or-restart nginx")
    assert log.index("systemctl enable winnow-firewall.service") < loaded


@pytest.mark.parametrize("external_ip", ["auto", "", "my.server.example", "203.0.113"])
def test_an_external_ip_that_is_not_an_address_is_refused_before_anything_changes(
    tmp_path: Path, external_ip: str
) -> None:
    done, root = _install(tmp_path, external_ip)
    assert done.returncode == 1
    assert "EXTERNAL_IP" in done.stderr
    assert not (root / "sudo.log").exists()
