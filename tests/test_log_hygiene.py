from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
PATTERNS = (
    re.compile(r"(?i)(sk-[A-Za-z0-9_-]{20,}|gsk_[A-Za-z0-9_-]{20,})"),
    re.compile(r"(?i)(authorization:\s*bearer\s+[A-Za-z0-9._-]+)"),
)


def test_repository_text_does_not_contain_api_keys_or_bearer_tokens() -> None:
    allowed = {".git", "__pycache__", ".pytest_cache"}
    violations: list[str] = []

    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in allowed for part in path.parts):
            continue
        if path.suffix.lower() in {".pdf", ".pyc", ".png", ".jpg", ".jpeg"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for pattern in PATTERNS:
            if pattern.search(text):
                violations.append(str(path.relative_to(ROOT)))

    assert not violations, f"Sensitive credentials found in: {violations}"
