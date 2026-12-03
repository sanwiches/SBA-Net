import os
import sys
import time
import torch
import multiprocessing
from types import SimpleNamespace

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.config import cfg
from core.train import make_cam, make_boundary_label


DATA = "/home/data2/XintongHu/GeleNet/datasets/weak_downloads_20261119/SBA-Net_S-EOR/inspection_extracted_v1/S-EOR/train"

MEAN = "/home/data2/XintongHu/GeleNet/datasets/weak_downloads_20261119/SBA-Net_S-EOR/inspection_extracted_v1/S-EOR/S-EOR-mean-std.mat"

CKPT = "/home/data2/XintongHu/GeleNet/experiments/sbanet_A_cam_20261202_172156/checkpoints/res50_cam_attention.pth"


def main():

    # 强制检查：只允许使用物理GPU 1
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1", \
        "CUDA_VISIBLE_DEVICES 必须设置为 1"

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("可见GPU数量:", torch.cuda.device_count(), flush=True)

    assert os.path.isdir(DATA)
    assert os.path.isfile(MEAN)
    assert os.path.isfile(CKPT)

    ts = time.strftime("%Y%m%d_%H%M%S")

    EXP = os.path.join(
        "/home/data2/XintongHu/GeleNet/experiments",
        "sbanet_s_eor_normfix_tf030_" + ts
    )

    cam_out_dir = os.path.join(EXP, "cam")
    cam_vis_dir = os.path.join(EXP, "cam_vis")
    boundary_label_dir = os.path.join(EXP, "boundary_label")

    os.makedirs(cam_out_dir, exist_ok=True)
    os.makedirs(cam_vis_dir, exist_ok=True)
    os.makedirs(boundary_label_dir, exist_ok=True)

    cfg.DATASET.TRAIN_SET = DATA
    cfg.DATASET.MEAN_STD = MEAN

    args = SimpleNamespace(
        seed=5,
        cam_weights_name=CKPT,
        cam_out_dir=cam_out_dir,
        cam_vis_dir=cam_vis_dir,
        boundary_label_dir=boundary_label_dir,
        conf_fg_thres=0.30,
        conf_bg_thres=0.07,
        window_size=13,
        theta_scale=0.30,
        theta_diff=0.10,
        boundary_labels={
            'BG': 0,
            'FG': 50,
            'BOUNDARY_FG_FG': 100,
            'BOUNDARY_FG_BG': 150,
            'IGNORE': 200
        }
    )

    print("=" * 70, flush=True)
    print("S-EOR FULL PREPARATION", flush=True)
    print("Experiment:", EXP, flush=True)
    print("GPU: Physical GPU 1", flush=True)
    print("Images: 1400", flush=True)
    print("=" * 70, flush=True)

    print("\n[1/2] Generating CAM...", flush=True)

    make_cam.run(args)

    print("\n[2/2] Generating Boundary Labels...", flush=True)

    make_boundary_label.run(args)

    print("\nFULL PREPARATION DONE", flush=True)
    print("Experiment:", EXP, flush=True)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
