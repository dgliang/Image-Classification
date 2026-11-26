"""Safe extraction, image audit and fixed official/development splits."""
import csv
import hashlib
import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
FOOD = ['sushi', 'tacos', 'takoyaki', 'tiramisu', 'tuna_tartare', 'waffles']
IMAGENETTE = dict(zip(
    ['n01440764', 'n02102040', 'n02979186', 'n03000684', 'n03028079',
     'n03394916', 'n03417042', 'n03425413', 'n03445777', 'n03888257'],
    ['tench', 'English springer', 'cassette player', 'chain saw', 'church',
     'French horn', 'garbage truck', 'gas pump', 'golf ball', 'parachute']))
DATASETS = {
    'food': ('PJ2--food_101_dataset.tgz', 'food-101-coursework-6classes'),
    'imagenette': ('PJ2--imagenette2-320.tgz', 'imagenette2-320'),
}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_image(path, max_side=320):
    # imdecode + fromfile also works for Chinese Windows paths.
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot decode image: {path}')
    height, width = image.shape[:2]
    if max_side and max(height, width) > max_side:
        scale = max_side / max(height, width)
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    return image


def safe_extract(archive, destination, expected_root):
    """Extract only regular files/directories under the expected dataset root."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'r:gz') as source:
        for member in source:
            name = member.name.replace('\\', '/')
            parts = PurePosixPath(name).parts
            if (not parts or parts[0] != expected_root or '..' in parts
                    or any(':' in p for p in parts) or name.startswith('/')):
                raise ValueError(f'Unsafe archive member: {member.name}')
            target = destination.joinpath(*parts)
            if not target.resolve().is_relative_to(destination):
                raise ValueError(f'Archive member escapes destination: {member.name}')
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as incoming, target.open('wb') as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
            else:
                raise ValueError(f'Links/special members are not supported: {member.name}')


def prepare(name, archives, data_dir):
    archive_name, folder = DATASETS[name]
    archive = Path(archives) / archive_name
    if not archive.is_file():
        raise FileNotFoundError(f'Archive missing: {archive}. Download it from the course page '
                                'into data/, or specify --archives. See README.')
    with archive.open('rb') as handle:
        if handle.read(200).startswith(b'version https://git-lfs.github.com/spec/v1'):
            raise ValueError(f'{archive} is a Git LFS pointer, not the dataset. '
                             'Run git lfs pull or download the original archive from the course page.')
    data_dir = Path(data_dir).resolve()
    print(f'[{name}] hashing archive...', flush=True)
    with archive.open('rb') as handle:
        archive_sha = hashlib.file_digest(handle, 'sha256').hexdigest()
    marker = data_dir / f'{name}_extracted.json'
    if not marker.exists() or json.loads(marker.read_text())['sha256'] != archive_sha:
        print(f'[{name}] extracting {archive_name}...', flush=True)
        safe_extract(archive, data_dir, folder)
        write_json(marker, {'sha256': archive_sha})
    base = data_dir / folder
    names = FOOD if name == 'food' else list(IMAGENETTE.values())
    rows = []
    for split in ['train', 'test']:
        if name == 'food':
            ids = (base / 'meta' / f'{split}.txt').read_text().splitlines()
            entries = [(base / 'images' / f'{item}.jpg', FOOD.index(item.split('/')[0]))
                       for item in ids if item.strip()]
        else:
            part = 'train' if split == 'train' else 'val'
            entries = [(p, i) for i, code in enumerate(IMAGENETTE)
                       for p in sorted((base / part / code).glob('*'))
                       if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
        for path, label in tqdm(entries, desc=f'{name}: audit {split}'):
            read_image(path, max_side=0)  # Fail loudly; never silently drop samples.
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            relative = path.relative_to(data_dir).as_posix()
            rows.append({'image_id': relative, 'path': relative, 'label': label,
                         'class_name': names[label], 'official_split': split, 'sha256': digest})
    counts = {s: sum(r['official_split'] == s for r in rows) for s in ['train', 'test']}
    expected = {'train': 4500, 'test': 1500} if name == 'food' else {'train': 9469, 'test': 3925}
    if counts != expected:
        raise ValueError(f'{name}: expected {expected}, found {counts}')
    if len({r['image_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate paths in dataset manifest')
    if name == 'food':
        for label in range(6):
            for split, count in [('train', 750), ('test', 250)]:
                assert sum(r['label'] == label and r['official_split'] == split for r in rows) == count
    train_hashes = {r['sha256'] for r in rows if r['official_split'] == 'train'}
    test_hashes = {r['sha256'] for r in rows if r['official_split'] == 'test'}
    overlap = sorted(train_hashes & test_hashes)
    audit = {'archive_sha256': archive_sha, 'counts': counts, 'class_names': names,
             'cross_split_duplicate_hashes': overlap,
             'duplicate_file_count': len(rows) - len({r['sha256'] for r in rows})}
    write_json(data_dir / f'{name}_audit.json', audit)
    write_json(data_dir / f'{name}_manifest.json', rows)
    write_csv(data_dir / f'{name}_manifest.csv', rows)
    if overlap:
        print(f'WARNING: {len(overlap)} duplicate contents cross official splits; see audit JSON. '
              'Official split preserved.', flush=True)
    print(f'[{name}] ready: {counts}', flush=True)


def make_splits(rows, seed=42, val_fraction=0.2, limit=0):
    """Subsample smoke profiles before splitting; official test is never used for tuning."""
    rng = np.random.default_rng(seed)
    selected = []
    for split in ['train', 'test']:
        for label in sorted({r['label'] for r in rows}):
            group = sorted((r for r in rows if r['official_split'] == split and r['label'] == label),
                           key=lambda r: r['image_id'])
            if limit and len(group) > limit:
                indices = sorted(rng.choice(len(group), size=limit, replace=False).tolist())
                group = [group[i] for i in indices]
            selected.extend(group)
    train = [r for r in selected if r['official_split'] == 'train']
    test = [r for r in selected if r['official_split'] == 'test']
    fit, val = train_test_split(train, test_size=val_fraction, random_state=seed,
                                stratify=[r['label'] for r in train])
    return {'fit': sorted(fit, key=lambda r: r['image_id']),
            'val': sorted(val, key=lambda r: r['image_id']), 'train': train, 'test': test}
