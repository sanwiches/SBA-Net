import os
import sys
import csv
import json
import hashlib
import argparse
import subprocess

from pathlib import Path
from collections import Counter

import numpy as np
from scipy.io import loadmat
from PIL import Image

import ctypes


NESSNET_COMMIT = "7b3d6316fab568637315751ce406c41d6b75e93a"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def get_cells(path):
    segs = loadmat(
        str(path),
        variable_names=["segs"]
    )["segs"]

    if segs.ndim == 2 and segs.shape[0] == 1:
        raw = list(segs[0])
    elif segs.ndim == 2 and segs.shape[1] == 1:
        raw = list(segs[:, 0])
    else:
        raw = list(segs.ravel())

    cells = []

    for x in raw:
        while (
            isinstance(x, np.ndarray)
            and x.dtype == object
            and x.size == 1
        ):
            x = x.item()

        cells.append(np.asarray(x))

    return cells


def index_files(folder, suffixes):
    result = {}

    for p in folder.iterdir():
        if not p.is_file():
            continue

        if p.suffix.lower() not in suffixes:
            continue

        key = p.stem.lower()

        if key in result:
            raise RuntimeError("重复文件ID: " + key)

        result[key] = p

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-root", required=True)
    parser.add_argument("--train-mat", required=True)
    parser.add_argument("--test-mat", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--repo", required=True)

    parser.add_argument(
        "--sample",
        action="append",
        default=[],
        help="例如 --sample train:0001"
    )

    args = parser.parse_args()

    data_root = Path(args.data_root)
    mat_dirs = {
        "train": Path(args.train_mat),
        "test": Path(args.test_mat)
    }

    output_root = Path(args.output)
    library_path = Path(args.library)
    repo = Path(args.repo)

    if output_root.exists():
        raise RuntimeError(
            "输出目录已经存在，禁止覆盖: "
            + str(output_root)
        )

    if not library_path.is_file():
        raise RuntimeError("C++动态库不存在")

    lib = ctypes.CDLL(str(library_path))

    fn = lib.ness_map0_edge
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int
    ]
    fn.restype = None

    samples = {}

    for item in args.sample:
        split, name = item.split(":", 1)

        if split not in ("train", "test"):
            raise ValueError("split必须为train或test")

        samples.setdefault(split, []).append(name.lower())

    selected_splits = (
        sorted(samples)
        if args.sample
        else ["train", "test"]
    )

    output_root.mkdir(parents=True)

    records = []

    for split in selected_splits:

        print("\n==========", split, "==========")

        image_dir = data_root / split / "image"

        images = index_files(
            image_dir,
            {".jpg", ".jpeg", ".png"}
        )

        mats = index_files(
            mat_dirs[split],
            {".mat"}
        )

        if set(images) != set(mats):
            raise RuntimeError(
                split + ": RGB与MAT文件ID不匹配"
            )

        if args.sample:
            names = samples[split]

            missing = set(names) - set(images)

            if missing:
                raise RuntimeError(
                    "指定样本不存在: " + str(missing)
                )
        else:
            names = sorted(images)

        (output_root / split).mkdir()

        for i, name in enumerate(names, 1):

            mat_path = mats[name]
            image_path = images[name]

            cells = get_cells(mat_path)

            if not cells:
                raise RuntimeError(name + ": MAT无层级")

            # 固定使用 NESS-Net map[0]
            labels = np.asarray(cells[-1])

            if labels.ndim != 2:
                raise RuntimeError(name + ": 区域图不是二维")

            if not np.issubdtype(labels.dtype, np.number):
                raise RuntimeError(name + ": 区域图不是数值类型")

            if not np.isfinite(labels).all():
                raise RuntimeError(name + ": 存在NaN或Inf")

            if not np.equal(labels, np.rint(labels)).all():
                raise RuntimeError(name + ": 区域编号不是整数")

            labels = np.ascontiguousarray(
                labels,
                dtype=np.int64
            )

            h, w = labels.shape

            with Image.open(image_path) as im:
                rgb_size = im.size

            if rgb_size != (w, h):
                raise RuntimeError(
                    name + ": RGB与MAT尺寸不一致"
                )

            region_count = int(np.unique(labels).size)

            if region_count < 2:
                raise RuntimeError(
                    name + ": 区域数量不足"
                )

            edge = np.zeros(
                (h, w),
                dtype=np.uint8
            )

            fn(
                labels.ctypes.data_as(
                    ctypes.POINTER(ctypes.c_int64)
                ),
                edge.ctypes.data_as(
                    ctypes.POINTER(ctypes.c_uint8)
                ),
                h,
                w
            )

            edge_pixels = int(np.count_nonzero(edge))

            total_pixels = h * w

            if edge_pixels <= 0 or edge_pixels >= total_pixels:
                raise RuntimeError(
                    name + ": 边界像素数量异常"
                )

            # 官方扫描输出255，训练标签映射为150
            encoded = np.where(
                edge > 0, 150, 0
            ).astype(np.uint8)

            output_path = output_root / split / (
                image_path.stem + ".png"
            )

            Image.fromarray(encoded, mode="L").save(
                output_path
            )

            # 保存后重新检查
            with Image.open(output_path) as im:
                saved = np.asarray(im)

            if saved.shape != (h, w):
                raise RuntimeError(name + ": 输出尺寸异常")

            if not set(np.unique(saved).tolist()).issubset({0, 150}):
                raise RuntimeError(name + ": 输出标签编码异常")

            if not np.array_equal(saved, encoded):
                raise RuntimeError(name + ": 保存后标签发生变化")

            ratio = edge_pixels / total_pixels * 100

            records.append({
                "split": split,
                "id": image_path.stem,
                "layers": len(cells),
                "regions_map0": region_count,
                "height": h,
                "width": w,
                "edge_pixels": edge_pixels,
                "total_pixels": total_pixels,
                "edge_ratio_percent": ratio,
                "source_mat": str(mat_path),
                "source_rgb": str(image_path),
                "source_mat_sha256": sha256(mat_path),
                "source_rgb_sha256": sha256(image_path),
                "output": str(output_path),
                "output_sha256": sha256(output_path)
            })

            if i % 100 == 0 or i == len(names):
                print(
                    "进度:",
                    i, "/", len(names),
                    "当前样本:", name,
                    "区域:", region_count,
                    "边界占比:", round(ratio, 4), "%"
                )

    if not records:
        raise RuntimeError("没有生成任何标签")

    fields = list(records[0].keys())

    with open(
        output_root / "manifest.csv",
        "w",
        newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "nessnet_source_commit": NESSNET_COMMIT,
        "selection": "MAT cells[-1] == NAMLab map[0]",
        "label_encoding": {
            "non_edge": 0,
            "edge": 150,
            "ignore": "not generated"
        },
        "generated_samples": len(records),
        "splits": {}
    }

    for split in selected_splits:

        subset = [
            r for r in records
            if r["split"] == split
        ]

        ratios = np.array([
            r["edge_ratio_percent"]
            for r in subset
        ])

        summary["splits"][split] = {
            "count": len(subset),
            "edge_ratio_min": float(ratios.min()),
            "edge_ratio_p25": float(np.percentile(ratios, 25)),
            "edge_ratio_median": float(np.median(ratios)),
            "edge_ratio_p75": float(np.percentile(ratios, 75)),
            "edge_ratio_max": float(ratios.max()),
            "layer_distribution": dict(
                Counter(str(r["layers"]) for r in subset)
            )
        }

    summary["generator_sha256"] = sha256(Path(__file__))
    summary["cpp_sha256"] = sha256(
        repo / "tools/nessboundary/edge_map0.cpp"
    )
    summary["library_sha256"] = sha256(library_path)

    summary["git_commit"] = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        text=True
    ).strip()

    with open(
        output_root / "generation_summary.json",
        "w"
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\n========== GENERATION COMPLETE ==========")
    print("输出目录:", output_root)
    print("生成数量:", len(records))
    print("Manifest:", output_root / "manifest.csv")
    print("Summary:", output_root / "generation_summary.json")


if __name__ == "__main__":
    main()
