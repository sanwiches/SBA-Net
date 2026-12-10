import sys
import csv
import numpy as np
from pathlib import Path
from scipy.io import loadmat
from PIL import Image, ImageDraw, ImageFont, ImageOps

DATA = Path(sys.argv[1])
TRAIN_REG = Path(sys.argv[2])
TEST_REG = Path(sys.argv[3])
OUT = Path(sys.argv[4])

OUT.mkdir(parents=True)

def get_cells(path):
    mat = loadmat(str(path), variable_names=['segs'])
    segs = mat['segs']

    if segs.ndim == 2 and segs.shape[0] == 1:
        raw = list(segs[0])
    elif segs.ndim == 2 and segs.shape[1] == 1:
        raw = list(segs[:, 0])
    else:
        raw = list(segs.ravel())

    cells = []
    for x in raw:
        while isinstance(x, np.ndarray) and x.dtype == object and x.size == 1:
            x = x.item()
        cells.append(np.asarray(x))

    return cells

def official_edge(labels):
    """按 NESS-Net C++ map[0] 的扫描逻辑生成二值边界。"""
    h, w = labels.shape
    mark = np.zeros((h, w), dtype=np.uint8)

    for m in range(h):
        for n in range(w):
            vertical = (
                m >= 1 and m < h - 1
                and labels[m-1, n] != labels[m+1, n]
                and mark[m-1, n] == 0
                and mark[m+1, n] == 0
            )

            horizontal = (
                n >= 1 and n < w - 1
                and labels[m, n-1] != labels[m, n+1]
                and mark[m, n-1] == 0
                and mark[m, n+1] == 0
            )

            if (mark[m, n] == 0 and vertical) or horizontal:
                mark[m, n] = 255

    return mark

def collect(split, reg_dir):
    image_dir = DATA / split / 'image'

    images = {
        p.stem.lower(): p
        for p in image_dir.iterdir()
        if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}
    }

    mats = {
        p.stem.lower(): p
        for p in reg_dir.glob('*.mat')
    }

    if set(images) != set(mats):
        raise RuntimeError(f'{split}: RGB/MAT 文件名不完全匹配')

    partial = []
    full = []

    for name in sorted(mats):
        cells = get_cells(mats[name])
        if len(cells) == 60:
            full.append(name)
        else:
            partial.append((name, len(cells)))

    print(f'{split}: 完整60层={len(full)}, 不完整={partial}')

    return images, mats, full, partial

train_images, train_mats, train_full, train_partial = collect(
    'train', TRAIN_REG
)
test_images, test_mats, test_full, test_partial = collect(
    'test', TEST_REG
)

if not train_full or not test_full or not train_partial or not test_partial:
    raise RuntimeError('样本类型不符合预期，停止生成')

samples = [
    ('train', 'train_0001', train_images, train_mats,
     '0001'),
    ('train', 'train_partial', train_images, train_mats,
     train_partial[0][0]),
    ('test', 'test_full', test_images, test_mats,
     test_full[0]),
    ('test', 'test_partial', test_images, test_mats,
     test_partial[0][0]),
]

records = []
visuals = []

for split, tag, images, mats, name in samples:
    cells = get_cells(mats[name])

    # MAT 逆序保存，最后一个 cell 对应 NAMLab map[0]
    labels = np.asarray(cells[-1])

    if labels.ndim != 2 or not np.isfinite(labels).all():
        raise RuntimeError(f'{tag}: 区域标签异常')

    with Image.open(images[name]) as im:
        rgb = im.convert('RGB')

    if labels.shape != (rgb.height, rgb.width):
        raise RuntimeError(f'{tag}: RGB与区域矩阵尺寸不一致')

    edge = official_edge(labels)
    edge_image = Image.fromarray(edge, mode='L')

    rgb_array = np.array(rgb)
    overlay_array = rgb_array.copy()
    overlay_array[edge > 0] = [255, 0, 0]
    overlay = Image.fromarray(overlay_array)

    rgb.save(OUT / f'{tag}_rgb.png')
    edge_image.save(OUT / f'{tag}_edge.png')
    overlay.save(OUT / f'{tag}_overlay.png')

    edge_ratio = float((edge > 0).mean() * 100)
    regions = int(np.unique(labels).size)

    records.append({
        'split': split,
        'name': name,
        'layers': len(cells),
        'selected_regions': regions,
        'height': rgb.height,
        'width': rgb.width,
        'edge_pixels': int((edge > 0).sum()),
        'edge_ratio_percent': edge_ratio
    })

    print(
        f'{tag}: layers={len(cells)}, '
        f'regions={regions}, '
        f'edge_ratio={edge_ratio:.3f}%'
    )

    visuals.append((tag, rgb, overlay, edge_image))

with open(OUT / 'preview_summary.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

# 生成四行三列的可视化检查图
tile_w, tile_h = 400, 300
row_h = 340

sheet = Image.new(
    'RGB',
    (tile_w * 3, row_h * len(visuals)),
    'white'
)
draw = ImageDraw.Draw(sheet)

for i, (tag, rgb, overlay, edge) in enumerate(visuals):
    draw.text((tile_w * 0 + 10, i*row_h + 5),
              f'{tag} - RGB', fill='black')
    draw.text((tile_w * 1 + 10, i*row_h + 5),
              f'{tag} - Overlay', fill='black')
    draw.text((tile_w * 2 + 10, i*row_h + 5),
              f'{tag} - Edge', fill='black')

    for j, im in enumerate([rgb, overlay, edge.convert('RGB')]):
        thumb = ImageOps.contain(im, (tile_w-12, tile_h-12))
        x = j*tile_w + (tile_w-thumb.width)//2
        y = i*row_h + 25 + (tile_h-thumb.height)//2
        sheet.paste(thumb, (x, y))

sheet.save(OUT / 'contact_sheet.png')

print('\n预览生成完成：', OUT)
print('接触表：', OUT / 'contact_sheet.png')
