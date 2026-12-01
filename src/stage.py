import argparse
import json
from .common import CFG, MAN, model_path, save
from .provenance import sha256


def main(tokenizers_only=False, verify_only=False):
    from huggingface_hub import HfApi, snapshot_download
    names = ["base"] if tokenizers_only else list(CFG["models"])
    verified = []
    for name in names:
        repo, revision = CFG["models"][name]
        info = HfApi().model_info(repo, revision=revision)
        if info.sha != revision:
            raise ValueError(f"Revision mismatch for {repo}: {info.sha}")
        verified.append(dict(name=name, repo=repo, revision=info.sha,
                             license=info.card_data.get("license") if info.card_data else None))
        if verify_only:
            continue
        patterns = ["*.json", "*.txt", "*.model", "merges.txt"]
        if not tokenizers_only:
            patterns.append("*.safetensors")
        snapshot_download(repo, revision=revision, local_dir=model_path(name), allow_patterns=patterns,
                          ignore_patterns=["onnx/*", "openvino/*", "neuron/*"])
        files = {str(p.relative_to(model_path(name))): sha256(p)
                 for p in sorted(model_path(name).rglob("*")) if p.is_file() and ".cache" not in p.parts}
        suffix = "tokenizer" if tokenizers_only else "full"
        save(MAN / f"model-{name}-{suffix}.json", json.dumps(dict(repo=repo, revision=info.sha,
             license=info.card_data.get("license") if info.card_data else None,
             complete_weights=not tokenizers_only, sha256=files), indent=2))
    if verify_only:
        save(MAN / "model-revisions.json", json.dumps(verified, indent=2))
        print(json.dumps(verified, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--tokenizers-only", action="store_true", help="Stage only the small base tokenizer/config for CPU preflight")
    group.add_argument("--verify-only", action="store_true", help="Verify all repo revisions/licenses without downloading model files")
    args=parser.parse_args()
    main(args.tokenizers_only,args.verify_only)
