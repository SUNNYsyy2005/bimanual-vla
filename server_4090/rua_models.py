"""Pinned Fast-RUA releases. Run from the standalone dashboard host."""
import argparse
import hashlib
import subprocess
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path.home() / "rua-dashboard"
MODELS = {
    "4B": ("80e4eac50d9a9a63e3c828af3ab6b6ec41c4d101", 10350019328,
           "9df2b14eab3608b60ad6dbdf07471ec4c2b64304561edd988aeeeb713123aab2"),
    "9B": ("fe3303b771c8ffac285607e38e993d57e4840f80", 18819722392,
           "ef90734af6fdb8da482c58e4e73fd98b6af5520a39dd819f73f6836af384d1db"),
}
FILES = ("config.json", "generation_config.json", "processor_config.json",
         "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def directory(model):
    return ROOT / "models" / f"Fast-RUA-{model}-SFT"


def ready(model):
    path = directory(model)
    try:
        return ((path / ".verified").read_text().strip() == MODELS[model][2]
                and (path / "model.safetensors").stat().st_size == MODELS[model][1]
                and all((path / name).stat().st_size for name in FILES))
    except OSError:
        return False


def download(model):
    import fcntl
    path = directory(model)
    path.mkdir(parents=True, exist_ok=True)
    lock = (path / ".download.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if ready(model):
        return
    revision, size, digest = MODELS[model]
    if shutil.disk_usage(path).free < size + 2 * 1024**3:
        raise OSError("Insufficient free disk space for checkpoint")
    url = f"https://hf-mirror.com/Haodong082399/{path.name}/resolve/{revision}/"
    curl = ["curl", "-fsSL", "--retry", "4", "--connect-timeout", "30", "--max-time", "900"]
    for name in FILES:
        temp = path / (name + ".part")
        subprocess.run([*curl, "-o", temp, url + name], check=True)
        temp.replace(path / name)
    name = "model.safetensors"
    part = path / (name + ".part")
    block = 64 * 1024**2
    with part.open("r+b" if part.exists() else "w+b") as output:
        start = output.seek(0, 2)
        if start > size:
            raise ValueError("Oversized partial checkpoint")

        def chunk(offset):
            end = min(offset + block, size)
            segment = path / f".chunk-{offset}"
            if not segment.exists() or segment.stat().st_size != end - offset:
                subprocess.run([*curl, "-r", f"{offset}-{end-1}", "-o", segment,
                                url + name], check=True)
            if segment.stat().st_size != end - offset:
                raise ValueError("Invalid response length")
            return segment

        with ThreadPoolExecutor(max_workers=8) as pool:
            for segment in pool.map(chunk, range(start, size, block)):
                with segment.open("rb") as src:
                    while data := src.read(1024**2):
                        output.write(data)
                output.flush()
                segment.unlink()
                print(f"{output.tell()} / {size}", flush=True)
        output.seek(0)
        checksum = hashlib.sha256()
        while data := output.read(4 * 1024**2):
            checksum.update(data)
        if checksum.hexdigest() != digest:
            part.replace(path / (name + ".invalid"))
            raise ValueError("Model SHA256 mismatch")
    part.replace(path / name)
    (path / ".verified").write_text(digest + "\n")
    print(f"{model} verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    download(parser.parse_args().model)
