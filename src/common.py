import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/pilot.yaml").read_text())
RAW = ROOT / "data/raw"
GEN = ROOT / "data/generated"
MAN = ROOT / "data/manifests"
RESULTS = ROOT / "results"


def model_path(name):
    repo, rev = CFG["models"][name]
    return ROOT / CFG["model_dir"] / repo.split("/")[-1] / rev


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(content)
    tmp.replace(path)


def write_rows(path, records):
    save(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def manifest():
    files = sorted([*RAW.glob("*.jsonl"), *GEN.glob("*"), *MAN.glob("generation-requests.jsonl")])
    save(MAN / "SHA256SUMS", "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n"
        for p in files if p.is_file() and p.suffix != ".part"))


def model_dtype(torch, generator=False):
    """bf16 on A100-class GPUs; V100 lacks bf16, so fall back to fp16 for generation and fp32 for OLMo."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16 if generator else torch.float32
