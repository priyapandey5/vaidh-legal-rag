import hashlib
import json
from pathlib import Path

ROOT = Path("Applied_AI_Student_Pack")
manifest_path = ROOT / "file_manifest.json"
req_path = ROOT / "data" / "required_inputs.json"

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
missing = []
mismatched = []

for entry in manifest["files"]:
    p = ROOT / entry["path"]
    if not p.exists():
        missing.append(entry["path"])
        continue
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if digest != entry["sha256"]:
        mismatched.append(entry["path"])

req = json.loads(req_path.read_text(encoding="utf-8"))
print(f"Manifest files checked: {len(manifest['files'])}")
print(f"Missing: {len(missing)} | Hash mismatches: {len(mismatched)}")
print(f"required_inputs keys: {list(req.keys()) if isinstance(req, dict) else type(req)}")
if missing:
    print("Missing sample:", missing[:5])
if mismatched:
    print("Mismatch sample:", mismatched[:5])