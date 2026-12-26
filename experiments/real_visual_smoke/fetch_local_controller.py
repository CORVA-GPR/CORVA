"""Optional pinned local instruction model for real controller execution."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from fetch_assets import fetch

MODELS = {
    "3b": {"repository":"mlx-community/Qwen2.5-3B-Instruct-4bit",
           "revision":"4f83f8f146fdf28b512a06562b671d7af4fab457",
           "weight_sha256":"f212cf6fb9923281a09c135e05d43a052ee5ef7121f5b1dc0b0fb2de80f97cfd",
           "max_bytes":2_000_000_000},
    "7b": {"repository":"mlx-community/Qwen2.5-7B-Instruct-4bit",
           "revision":"c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed",
           "weight_sha256":"86110f368236b53cf4c2336f991a85703b17bcc60bb75f292b4002ec0219f071",
           "max_bytes":4_500_000_000},
}
FILES = ["added_tokens.json", "config.json", "merges.txt", "model.safetensors",
         "model.safetensors.index.json", "special_tokens_map.json", "tokenizer.json",
         "tokenizer_config.json", "vocab.json", "README.md"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-size", choices=MODELS, default="3b")
    args = parser.parse_args()
    root = Path(args.out)
    model = MODELS[args.model_size]

    def get(name):
        result = fetch(f"https://huggingface.co/{model['repository']}/resolve/{model['revision']}/{name}",
                       root / name, max_bytes=model["max_bytes"])
        if name == "model.safetensors" and result["sha256"] != model["weight_sha256"]:
            raise ValueError("model checkpoint differs from the pinned upstream LFS hash")
        print(json.dumps(result), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(get, FILES))
    (root / "model_source.json").write_text(json.dumps({"repository": model["repository"],
        "revision": model["revision"], "files": receipts, "execution_backend": "mlx",
        "asset_origin": "pinned_local_checkpoint"}, indent=2) + "\n")


if __name__ == "__main__":
    main()
