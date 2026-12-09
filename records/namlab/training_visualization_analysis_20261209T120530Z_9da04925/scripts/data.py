"""Reuse the actual fetch4 sample and mirror its one existing NumPy flip draw."""
import hashlib
import io
from pathlib import Path
import numpy as np
import torch


def numpy_states_equal(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


class RegionCacheMixin:
    def __init__(self, *args, cache_dir, records, **kwargs):
        self.cache_dir = Path(cache_dir)
        self.region_records = records
        super().__init__(*args, **kwargs)
        ids = [Path(p).stem for p in self.im_list]
        if len(ids) != len(set(ids)) or set(ids) != set(records):
            raise ValueError("Original loader IDs and reviewed cache IDs differ")

    def __getitem__(self, index):
        before = np.random.get_state()
        original = super().__getitem__(index)
        after = np.random.get_state()
        isolated_rng = np.random.RandomState(0)
        isolated_rng.set_state(before)
        flipped = bool(isolated_rng.randint(2))
        if not numpy_states_equal(after, isolated_rng.get_state()):
            raise ValueError("Original transform no longer consumes exactly one flip draw")
        sid = Path(self.im_list[index]).stem
        record = self.region_records[sid]
        for attribute, kind in (("im_list", "image"), ("scr_list", "scribble"), ("edge_list", "boundary"), ("grayimg_list", "gray")):
            path = Path(getattr(self, attribute)[index])
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["input_sha256"][kind]:
                raise ValueError("Real sample input changed: " + str(path))
        path = self.cache_dir / (sid + ".npz")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["cache_sha256"]:
            raise ValueError("Prepared cache changed: " + sid)
        with np.load(io.BytesIO(raw), allow_pickle=False) as cached:
            targets, masks, levels = cached["targets"], cached["masks"], cached["levels"]
        expected = (3, self.train_img_size, self.train_img_size)
        if targets.shape != expected or masks.shape != expected or levels.tolist() != record["selected_levels"]:
            raise ValueError("Cache shape/levels differ: " + sid)
        if not np.isin(targets, [0, 1]).all() or not np.isin(masks, [0, 1]).all():
            raise ValueError("Prepared target/mask is not binary")
        if np.any(targets[masks == 0]):
            raise ValueError("Ignored auxiliary targets must use a zero placeholder")
        if flipped:
            targets, masks = targets[:, :, ::-1], masks[:, :, ::-1]
        targets = torch.from_numpy(targets.astype(np.float32).copy())
        masks = torch.from_numpy(masks.astype(np.float32).copy())
        if len(original) != 5 or torch.any(masks * original[1]):
            raise ValueError("Auxiliary supervision overlaps observed scribbles: " + sid)
        return {"baseline": original, "region_targets": targets, "region_masks": masks,
                "image_id": sid, "flipped": flipped}


def region_dataset(base_class, dataset_dir, cache_dir, records, **kwargs):
    class RegionDataset(RegionCacheMixin, base_class):
        pass
    return RegionDataset(dataset_dir=str(dataset_dir), cache_dir=cache_dir, records=records, **kwargs)
