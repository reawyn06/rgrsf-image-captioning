"""Validate exact configuration or the recorded source rename migration."""
import json
from pathlib import Path


def resume_config_matches(saved, current):
    if saved == current:
        return True
    saved_hashes = saved.get("source_hashes")
    current_hashes = current.get("source_hashes")
    if not saved_hashes or not current_hashes:
        return False
    mapping_path = Path(__file__).with_name("checkpoint_source_renames.json")
    if not mapping_path.is_file():
        return False
    renames = json.loads(mapping_path.read_text(encoding="ascii"))
    other_saved = {key: value for key, value in saved.items() if key != "source_hashes"}
    other_current = {key: value for key, value in current.items() if key != "source_hashes"}
    scorer = other_saved.get("scorer", {})
    hashes = scorer.get("hashes", {})
    metrics = renames["grsf_eval_v2/metrics.py"]
    if hashes.get("metrics.py") == metrics["before"]:
        other_saved["scorer"] = dict(scorer, hashes={**hashes, "metrics.py": metrics["after"]})
    if other_saved != other_current:
        return False
    migrated = {}
    for path, digest in saved_hashes.items():
        entry = renames.get(path.replace(chr(92), "/"))
        if entry is None or digest != entry["before"] or entry["path"] in migrated:
            return False
        migrated[entry["path"]] = entry["after"]
    normalized = {path.replace(chr(92), "/"): digest for path, digest in current_hashes.items()}
    return len(normalized) == len(current_hashes) and migrated == normalized

