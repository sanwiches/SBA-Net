"""Fetch pinned upstream feature extractors and ImageNet weights (CPU only)."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import time
import urllib.request

HERE = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("SBA_ASSETS", HERE / "assets")).resolve()
MODELS = ("smt_tiny", "pvtv2_b2", "pkinet_s", "transnext_micro", "p2t_base")
SOURCES = {
    "smt.py": ("AFeng-x/SMT", "11e954d9b4d0f513397ba011669c7864fd94e5fb", "models/smt.py", "2f92bd50935d288f4c12a56a47b432e2da1c9afb016b0c8a1843f301299c0fde"),
    "p2t.py": ("yuhuan-wu/P2T", "acd5e64ddfef4320cbe8f774eb033d0846921a3d", "p2t.py", "8ea846eb987516ef866cbe0066601ec6b92fdd9f46e408d300ccdd181f97cb08"),
    "transnext.py": ("DaiShiResearch/TransNeXt", "c8a99743b60ac94ac8d2bf66ffe164a440dcfe21", "classification/transnext.py", "23e6dddd7936ffec1912ca043c51338bda1ea1d0a7faa75675e60afdbf27cd5b"),
    "attention_native.py": ("DaiShiResearch/TransNeXt", "c8a99743b60ac94ac8d2bf66ffe164a440dcfe21", "classification/attention_native.py", "cc73a4c6c992731be3ce2d655673f5d2f359a48df7394ee9bfb61e97a5293159"),
    "pkinet.py": ("PKINet/PKINet", "a33aa22d188c9946cc83fba60e3bb8ac0ec82ff7", "mmrotate/models/backbones/pkinet.py", "3bfe302aa83df8a2a42e511744d97037b6b4c2489027cac49b81625793475431"),
    "pki_utils.py": ("PKINet/PKINet", "a33aa22d188c9946cc83fba60e3bb8ac0ec82ff7", "mmrotate/models/utils/cnn.py", "71b02ed2cbd2694a8a77772e93c5ddaa12c29973c3a6aa61680c776334aa13f0"),
}
WEIGHTS = {
    "smt_tiny": "https://github.com/AFeng-x/SMT/releases/download/v1.0.0/smt_tiny.pth",
    "pvtv2_b2": "https://huggingface.co/timm/pvt_v2_b2.in1k/resolve/main/pytorch_model.bin",
    "pkinet_s": "https://1drv.ms/u/c/9ce9a57f1a400a74/EXQKQBp_pekggJxrAAAAAAAB46whGHAZkAw-Pnkwgc_OWQ?download=1",
    "transnext_micro": "https://huggingface.co/DaiShiResearch/transnext-micro-224-1k/resolve/main/transnext_micro_224_1k.pth",
    "p2t_base": "https://drive.google.com/file/d/1iZoWexUTPUDSIZiJHNRt2zZl2kFj68F4/view",
}
WEIGHT_SHA256 = {
    "smt_tiny": "3e3d011c81b809f3d4934d04e8a7012247a45c9ba269a00a178ef53bcc3f84e8",
    "pvtv2_b2": "1614415163a59a25b403cf0833d37f332208c90ba645685e138401db1f58d217",
    "transnext_micro": "18dbc88e9c1eb3b3f7801f91f61ef25db56a276a2ee85c4ae3e940c832410d8f",
    "p2t_base": "438da7b808f975fe90e90a4212dd4b9a0e1d555c995229c44bbcd5659d13e983",
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_file(path):
    if path.stat().st_size < 1000000:
        return False
    with path.open("rb") as f:
        return f.read(2) in (b"PK", b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")


def fetch(url, target, digest=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    valid = lambda p: sha(p) == digest if digest else tensor_file(p)
    if target.exists():
        if not valid(target):
            raise ValueError("Invalid cached file: " + str(target))
        return
    fd, name = tempfile.mkstemp(dir=target.parent, suffix=".part")
    os.close(fd)
    tmp = Path(name)
    try:
        if "drive.google.com/file/d/" in url:
            import gdown
            if not gdown.download(id=url.split("/d/")[1].split("/")[0], output=name, quiet=False):
                raise RuntimeError("Google Drive download failed")
        else:
            req = urllib.request.Request(url, headers={"User-Agent": "SBA-Net research downloader"})
            with urllib.request.urlopen(req, timeout=60) as src, tmp.open("wb") as dst:
                import shutil
                shutil.copyfileobj(src, dst, 1024 * 1024)
        if not valid(tmp):
            raise ValueError("Unexpected download (wrong hash or not a PyTorch checkpoint): " + url)
        os.replace(str(tmp), str(target))
    finally:
        if tmp.exists():
            tmp.unlink()


def source_text(name):
    path = ASSETS / "source" / name
    if sha(path) != SOURCES[name][3]:
        raise ValueError("Upstream source digest differs: " + str(path))
    return path.read_text(encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-only", action="store_true")
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    args = parser.parse_args()
    jobs = [("https://raw.githubusercontent.com/{}/{}/{}".format(*spec[:3]), ASSETS/"source"/name, spec[3])
            for name, spec in SOURCES.items()]
    if not args.sources_only:
        jobs.extend((WEIGHTS[n], ASSETS/"weights"/(n+".pth"), WEIGHT_SHA256.get(n)) for n in args.models)
    errors = []
    for url, path, digest in jobs:
        for attempt in range(2):
            try:
                fetch(url, path, digest)
                print("Ready:", path, flush=True)
                break
            except Exception as exc:
                if attempt:
                    errors.append("{} -> {}: {}".format(url, path, exc))
                else:
                    time.sleep(1)
    if errors:
        sys.exit("\n".join(errors))


if __name__ == "__main__":
    main()
