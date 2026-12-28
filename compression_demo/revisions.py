"""Immutable revisions for remote benchmark inputs."""

import json
import os
import re
from pathlib import Path

REVISIONS = {
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "wikitext": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "Salesforce/wikitext": "b08601e04326c79dfdd32d625aee71d232d685c3",
}


def revision_for(name: str) -> str | None:
    """Use local files as supplied. Require a commit for every Hub repository."""
    if Path(name).exists():
        return None
    overrides = json.loads(os.environ.get("COMPRESSION_DEMO_REVISIONS", "{}"))
    if not isinstance(overrides, dict):
        raise ValueError("COMPRESSION_DEMO_REVISIONS must be a JSON object")
    revision = overrides.get(name, REVISIONS.get(name))
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"Set a full commit SHA for {name} in COMPRESSION_DEMO_REVISIONS")
    return revision
