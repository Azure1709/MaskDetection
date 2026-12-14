"""Build the binary mask-presence dataset, preserving the original benchmark split."""
import hashlib
import xml.etree.ElementTree as ET

from sklearn.model_selection import train_test_split


def partition(keys, gt):
    def split(items, fraction):
        strata = [str(sorted({label for _, label in gt[key]})) for key in items]
        return train_test_split(items, test_size=fraction, random_state=42, stratify=strata)

    train, rest = split(keys, .30)
    val, test = split(rest, .50)
    return dict(train=train, val=val, test=test)


def prepare(root, reserved=()):
    labels = {'with_mask': 0, 'mask_weared_incorrect': 0, 'without_mask': 1}
    cohorts = [[], []]
    excluded = []
    for path in sorted((root / 'annotations').glob('*.xml')):
        objects = ET.parse(path).findall('object')
        names = [obj.findtext('name') for obj in objects]
        if not objects or any(name not in labels for name in names):
            excluded.append(path.stem)
            continue
        rows = []
        for obj, name in zip(objects, names):
            box = [int(obj.findtext('bndbox/' + edge)) for edge in ('xmin', 'ymin', 'xmax', 'ymax')]
            rows.append((box, labels[name]))
        cohorts[int('mask_weared_incorrect' in names)].append((path.stem, rows))

    gt, seen = {}, set()
    groups = dict(train=[], val=[], test=[], regression=[])
    for cohort in cohorts:  # Deduplicate the original benchmark first.
        keys = []
        for key, rows in cohort:
            digest = hashlib.sha256((root / 'images' / (key + '.png')).read_bytes()).digest()
            if digest in seen:
                excluded.append(key)
                continue
            seen.add(digest)
            gt[key] = rows
            if key in reserved:
                groups['regression'].append(key)
            else:
                keys.append(key)
        if keys:
            for name, items in partition(keys, gt).items():
                groups[name].extend(items)
    return {'groups': groups, 'gt': gt}, excluded
