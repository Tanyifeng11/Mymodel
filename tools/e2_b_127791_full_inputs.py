"""读取 BF 官方全量测试清单和已知训练商品根。"""

from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath

from tools.e2_f68_e1_outwear_independent import product


CATEGORIES = ('dress', 'outwear', 'pants', 'top', 'bag')
SEED = 42


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training_exposure(args):
    protocol = args.validation_protocol
    if not isinstance(protocol, dict):
        protocol = read(Path(protocol))
    base_manifest = Path(args.base_checkpoint).parents[4] / 'training_manifest.json'
    base_sha = sha256(base_manifest)
    if base_sha != protocol['base_train_manifest_sha256']:
        raise ValueError(f'训练清单 SHA256 不符: {base_manifest}')
    base_rows = read(base_manifest)
    base = {product(row['cloth']) for row in base_rows}
    if None in base:
        raise ValueError('E2 底座训练清单存在无法解析的商品根')

    pool = {}
    for row in protocol['pairs']:
        if row['split'] != 'train':
            continue
        case = row['case_id']
        root = product(row['gt'])
        if case in pool or root is None:
            raise ValueError(f'B 训练候选身份重复或商品根无效: {case}')
        pool[case] = root
    consumed = list(args.b_training_cases)
    actual = set(consumed)
    if not actual or not actual <= pool.keys():
        raise ValueError(f'B 实际训练身份与扩展训练清单不符: {sorted(actual - pool.keys())[:10]}')
    trained = {pool[case] for case in actual}
    details = dict(
        e2_manifest_path=str(base_manifest), e2_manifest_sha256=base_sha,
        e2_manifest_rows=len(base_rows), e2_unique_products=len(base),
        b_train_presentations=len(consumed), b_train_cases=len(actual), b_train_products=len(trained),
        b_pool_cases=len(pool), b_pool_products=len(set(pool.values())),
        scope='E2 checkpoint manifest and actual consumed cases from 127720 and 127791 B',
    )
    return base, trained, set(pool.values()), details


def paired_path(value, category, kind, stem):
    path = PurePosixPath(value)
    if (path.is_absolute() or len(path.parts) != 4
            or path.parts[:3] != ('test', category, kind)
            or path.stem != stem or not path.suffix):
        raise ValueError(f'原配对路径不符: {value}')
    return path.as_posix()


def manifest(args):
    """返回官方顺序的完整测试配对和输入、训练覆盖审计。"""
    path = Path(args.project) / 'data/processed/bf_full_audit_v1/test_clean.json'
    data = Path(args.data)
    source = read(path)
    primary_bag = data/'test/bag'
    bag_source = primary_bag if primary_bag.is_dir() else data.parent/'old/BF/test/bag'
    base, trained, pool, exposure = training_exposure(args)
    counts = Counter()
    conditions = {name: Counter() for name in ('caption', 'sketch', 'texture', 'gt')}
    missing = {name: [] for name in ('sketch', 'texture', 'gt')}
    keys = {name: set() for name in ('sample_id', 'case_id', 'sketch', 'texture', 'gt')}
    products = Counter()
    pairs = []
    for row in source:
        identity = PurePosixPath(row['sample_id'])
        if len(identity.parts) != 3 or identity.parts[0] != 'test' or identity.parts[1] not in CATEGORIES:
            raise ValueError(f'非正式测试身份或未知类别: {row["sample_id"]}')
        category, stem = identity.parts[1:]
        caption = row['caption']
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f'原始文本为空: {identity}')
        image_paths = {
            name: paired_path(row[key], category, kind, stem)
            for name, key, kind in (('sketch', 'sketch', 'sketch'), ('texture', 'texture', 'texture'),
                                    ('gt', 'cloth', 'gt'))
        }
        root = product(image_paths['gt'])
        if root is None:
            raise ValueError(f'测试商品根无法解析: {identity}')
        if category == 'bag' and bag_source != primary_bag:
            image_paths = {key:str(bag_source.joinpath(*PurePosixPath(value).parts[2:]))
                           for key, value in image_paths.items()}
        pair = dict(
            case_id=f'{category}_{stem}', category=category, sample_id=identity.as_posix(),
            caption=caption, seed=SEED, product=root, **image_paths,
            seen_e2_training=root in base, seen_b_training=root in trained,
            seen_b_training_pool=root in pool, seen_known_training=root in base or root in trained,
        )
        for key in keys:
            if pair[key] in keys[key]:
                raise ValueError(f'官方清单键重复: {key}={pair[key]}')
            keys[key].add(pair[key])
        counts[category] += 1
        conditions['caption'][category] += 1
        products[root] += 1
        for name, relative in image_paths.items():
            if (data / relative).is_file():
                conditions[name][category] += 1
            else:
                missing[name].append(relative)
        pairs.append(pair)
    if set(counts) != set(CATEGORIES):
        raise ValueError(f'官方清单类别不完整: {dict(counts)}')
    absent = {name: dict(count=len(values), examples=values[:5]) for name, values in missing.items() if values}
    if absent:
        raise FileNotFoundError(f'官方测试清单有配对文件缺失: {absent}')

    def summarize(field):
        row_counts = Counter(pair['category'] for pair in pairs if pair[field])
        sample = {pair['product'] for pair in pairs if pair[field]}
        return dict(rows=sum(row_counts.values()), products=len(sample),
                    by_category={key: row_counts[key] for key in CATEGORIES})

    exposure.update({key: summarize(key) for key in (
        'seen_e2_training', 'seen_b_training', 'seen_b_training_pool', 'seen_known_training',
    )})
    audit = dict(
        manifest_path=str(path), manifest_sha256=sha256(path), official_count=len(source),
        bag_source=str(bag_source),
        selected_count=len(pairs), classes={key: counts[key] for key in CATEGORIES},
        garment_count=len(pairs) - counts['bag'], bag_count=counts['bag'],
        condition_counts={name: dict(total=sum(values.values()),
                                    by_category={key: values[key] for key in CATEGORIES})
                          for name, values in conditions.items()},
        key_unique_counts={name: len(values) for name, values in keys.items()},
        unique_products=len(products), repeated_product_roots=sum(n > 1 for n in products.values()),
        training_exposure=exposure,
    )
    return pairs, audit
