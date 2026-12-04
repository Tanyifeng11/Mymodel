"""Screen and register the BF-Fashion independent four-category panel."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re

from tools.e20_vae_edge_data import CATEGORIES, is_garment
from tools.e2_fft_experiment import read, sha, write
from tools.e2_followup_data import neutral_prompt


OFFICIAL = 'aef964c447574f7bb3cc040933f78a824a3c71d8d979ebc49b82a55cd4c5fd0f'
ID = re.compile(r'(?<!\d)(\d{4,}(?:_\d+)?)(?:\.[a-zA-Z]+)?$')
ID_KEYS = frozenset(('case', 'case_id', 'product', 'product_id', 'id', 'sample_id', 'uid',
                     'gt', 'cloth', 'target', 'donor_case', 'source_case', 'reference_case'))


def jsonlines(path):
    with path.open(encoding='utf-8-sig') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def roots(value):
    if isinstance(value, (str, int)):
        found = ID.search(str(value))
        if found:
            yield found.group(1).split('_', 1)[0]
    elif isinstance(value, dict):
        for key, node in value.items():
            if key in ID_KEYS or isinstance(node, (dict, list)):
                yield from roots(node)
    elif isinstance(value, list):
        for item in value:
            yield from roots(item)


def product(name):
    return name.rsplit('/', 1)[-1].split('_', 1)[0]


def exclusion_sources(files, universe):
    found, source = set(), {}
    for path in sorted(set(files)):
        support = set(roots(jsonlines(path) if path.suffix == '.jsonl' else read(path))) & universe
        if support:
            source[str(path.resolve())] = dict(matches=len(support), sha256=sha(path))
            found.update(support)
    return found, source


def linked_nodes(args):
    for row in jsonlines(args.audit / 'exact_duplicates.jsonl'):
        yield row['samples']
    candidates = [args.audit / 'near_duplicate_pairs_h4.jsonl']
    if args.sketch_links:
        candidates.append(args.sketch_links)
    for file in candidates:
        for row in jsonlines(file):
            yield row['left'] + row['right']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('official', 'audit', 'full_inputs', 'out'):
        parser.add_argument(f'--{name.replace("_", "-")}', type=Path, required=True)
    parser.add_argument('--used', type=Path, nargs='+', required=True)
    parser.add_argument('--sketch-links', type=Path)
    parser.add_argument('--draw', action='store_true')
    args = parser.parse_args()
    registered = jsonlines(args.official)
    official = {str(row['id']): row for row in registered}
    assert len(official) == len(registered) == 13201
    population = '\n'.join(sorted(f'{row["category"]}/{uid}' for uid, row in official.items())) + '\n'
    assert sha256(population.encode()).hexdigest() == OFFICIAL
    descriptions = {r['sample_id'].rsplit('/', 1)[-1]: r['caption']
                    for r in jsonlines(args.audit / 'test_clean.jsonl')}
    known, sources = exclusion_sources(args.used, {product(uid) for uid in official})
    eligible = [uid for uid in official if uid in descriptions and is_garment(dict(caption=descriptions[uid]))]
    parent = {uid: uid for uid in official}

    def family(uid):
        while parent[uid] != uid:
            parent[uid] = parent[parent[uid]]
            uid = parent[uid]
        return uid

    def join(ids):
        if ids:
            head = family(min(ids))
            for uid in ids:
                parent[family(uid)] = head

    by_root = defaultdict(list)
    for uid in official:
        by_root[product(uid)].append(uid)
    for ids in by_root.values():
        join(ids)
    by_sketch = defaultdict(list)
    for row in read(args.full_inputs):
        if row['case_id'] in official:
            by_sketch[row['sketch_source_sha256']].append(row['case_id'])
    for ids in by_sketch.values():
        join(ids)
    disputed = set()
    for samples in linked_nodes(args):
        ids = [path.rsplit('/', 1)[-1] for path in samples if path.startswith('test/')]
        ids = [uid for uid in ids if uid in official]
        join(ids)
        if any(not path.startswith('test/') or product(path) in known for path in samples):
            disputed.update(ids)
    blocked = {family(uid) for uid in official if product(uid) in known or uid in disputed}
    members = defaultdict(list)
    for uid in eligible:
        if family(uid) not in blocked:
            members[family(uid)].append(uid)
    # Unresolved cross-category components are unsuitable for stratified family sampling.
    strata = defaultdict(list)
    for key, ids in members.items():
        labels = {official[uid]['category'] for uid in ids}
        if len(labels) == 1:
            category = next(iter(labels))
            strata[category].append(dict(family=key, products=sorted(ids)))
    counts = {key: len(strata[key]) for key in CATEGORIES}
    q = min(125, *counts.values())
    report = dict(population_sha256=OFFICIAL, official_sha256=sha(args.official), seed=42,
                  family_evidence=['product_root', 'exact_sketch_sha256', 'exact_photo_sha256', 'photo_pHash_distance_le_4'],
                  family_metadata_available=False, development_sources=sources,
                  filtered_by_caption_or_bad_input=len(official) - len(eligible),
                  known_development_roots=len(known), unresolved_cross_split_ids=len(disputed),
                  eligible_families=counts, q=q, selected=[])
    if args.sketch_links:
        report['family_evidence'].append('sketch_DCT_pHash_lanczos_32px_distance_le_4')
        report['sketch_links_sha256'] = sha(args.sketch_links)
    if args.draw:
        rng = random.Random(42)
        for key in CATEGORIES:
            groups = sorted(strata[key], key=lambda row: row['family'])
            for group in rng.sample(groups, q):
                uid = rng.choice(group['products'])
                row = official[uid]
                report['selected'].append(dict(row, family=group['family'], candidate_members=group['products'],
                                               original_caption=descriptions[uid], prompt=neutral_prompt(descriptions[uid])))
    else:
        report['candidates'] = strata
    assert not args.out.exists(), f'Keep the earlier selection immutable: {args.out}'
    write(args.out, report)
    print('E20_PAPER_HELDOUT', counts, 'q', q, 'selected', len(report['selected']), flush=True)


if __name__ == '__main__':
    main()
