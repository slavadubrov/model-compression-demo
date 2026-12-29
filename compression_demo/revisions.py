"""Which commit of a Hugging Face repository the commands download."""

from __future__ import annotations

import json
import os
import re
import sys
from functools import cache
from pathlib import Path

WIKITEXT = "Salesforce/wikitext"

REVISIONS = {
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    WIKITEXT: "b08601e04326c79dfdd32d625aee71d232d685c3",
}


@cache  # say it once for each name, not at each download
def _say_newest(name: str) -> None:
    print(
        f"{name}: using the newest version. Set COMPRESSION_DEMO_REVISIONS to choose a commit.",
        file=sys.stderr,
    )


def revision_for(name: str) -> str | None:
    """Return the commit to download, or None for a local path and for the newest version."""
    if Path(name).exists():
        return None
    chosen = json.loads(os.environ.get("COMPRESSION_DEMO_REVISIONS", "{}"))
    if not isinstance(chosen, dict):
        raise ValueError("COMPRESSION_DEMO_REVISIONS must be a JSON object")
    revision = chosen.get(name, REVISIONS.get(name))
    if revision is None:
        _say_newest(name)
        return None
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"COMPRESSION_DEMO_REVISIONS needs a full commit SHA for {name}")
    return revision
