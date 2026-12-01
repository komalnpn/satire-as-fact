from huggingface_hub import snapshot_download
from .common import CFG, model_path

if __name__ == "__main__":
    for name, (repo, revision) in CFG["models"].items():
        snapshot_download(repo, revision=revision, local_dir=model_path(name),
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt"],
                          ignore_patterns=["onnx/*", "openvino/*", "neuron/*"])
