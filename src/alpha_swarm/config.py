"""Settings from environment variables (and an optional .env file in the working directory)."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "claude-sonnet-5-5"


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader: KEY=VALUE lines, quotes stripped, never overrides real env vars."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def find_sibling_fin_edgar(start: Path | None = None) -> Path | None:
    """A fin-edgar-mcp-server clone next to the working directory, if there is one."""
    base = (start or Path.cwd()).resolve()
    candidate = base.parent / "fin-edgar-mcp-server"
    return candidate if (candidate / "pyproject.toml").is_file() else None


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str | None = None
    model: str = DEFAULT_MODEL
    fin_edgar_dir: Path | None = None
    uv_path: str = "uv"

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip() or None
        if key and not key.startswith("sk-"):
            key = None  # placeholder such as "paste-your-key-here"
        fin_dir = (os.environ.get("FIN_EDGAR_DIR") or "").strip()
        return cls(
            anthropic_api_key=key,
            model=(os.environ.get("ALPHA_SWARM_MODEL") or DEFAULT_MODEL).strip(),
            fin_edgar_dir=Path(fin_dir).expanduser() if fin_dir else find_sibling_fin_edgar(),
            uv_path=shutil.which("uv") or "uv",
        )

    def fin_edgar_command(self) -> tuple[str, list[str]]:
        """How to start fin-edgar-mcp-server over stdio, mirroring its Claude Desktop config."""
        if self.fin_edgar_dir is None:
            raise RuntimeError(
                "Live mode needs fin-edgar-mcp-server. Set FIN_EDGAR_DIR (in .env or the "
                "environment) to your clone, or clone it next to this repo; or use offline mode."
            )
        d = self.fin_edgar_dir.resolve()
        if not (d / "pyproject.toml").is_file():
            raise RuntimeError(
                f"FIN_EDGAR_DIR={d} does not look like a fin-edgar-mcp-server clone."
            )
        args = ["--directory", d.as_posix(), "run"]
        env_file = d / ".env"
        if env_file.is_file():
            args += ["--env-file", env_file.as_posix()]
        args.append("fin-edgar-mcp")
        return self.uv_path, args
