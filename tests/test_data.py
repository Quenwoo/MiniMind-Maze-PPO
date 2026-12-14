import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from maze_rl.data import download_file, frozen_cohorts, prepare_data, read_jsonl
from maze_rl.env import MazeSpec, teacher_labels


def test_corrupt_cached_download_is_not_trusted(tmp_path, monkeypatch):
    payload = b'correct public data\n'
    expected = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / 'sub/file.jsonl'
    dest.parent.mkdir()
    dest.write_bytes(b'corrupt')
    calls = []

    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return payload

    def open_url(url, timeout):
        calls.append(url)
        return Response()

    monkeypatch.setattr('urllib.request.urlopen', open_url)
    assert download_file('sub/file.jsonl', tmp_path, expected).read_bytes() == payload
    download_file('sub/file.jsonl', tmp_path, expected)
    assert len(calls) == 1


def test_prepare_respects_public_soft_targets_and_removes_cross_split_maps(tmp_path, monkeypatch):
    def row(spec, name):
        labels = teacher_labels(spec)
        names = ('north', 'east', 'south', 'west')
        return {'id': name, 'metadata': {'environment_state': {
                    'game': 'grid_navigation', 'size': spec.size, 'walls': list(spec.walls),
                    'position': spec.start, 'goal': spec.goal}},
                'gold_probs': {'action': dict(zip(names, labels['choice'].tolist()))},
                'gold': {'solvable': bool(labels['noul'])}}

    fixture = tmp_path / 'fixture'
    fixture.mkdir()
    # Each official split has its own distinct map, plus a training row that
    # reuses a held-out map with a different start. It must be removed.
    splits = ('train', 'dev', 'calibration', 'test', 'ood')
    specs = [MazeSpec(4, tuple((0, i) for i in range(k)), (1, 0), (3, 3)) for k in range(5)]
    # k=4 and k=3 differ; all starts/goals remain on open cells.
    for i, split in enumerate(splits):
        rows = [row(specs[i], split)]
        if split == 'train':
            shared = MazeSpec(4, specs[3].walls, (2, 0), specs[3].goal)
            rows.append(row(shared, 'leaked-train-state'))
        (fixture / f'{split}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    empty = fixture / 'empty.jsonl'
    empty.write_text('')

    def fake_download(relative, raw, sha):
        if relative.startswith('stage2/'):
            return fixture / Path(relative).name
        return empty

    monkeypatch.setattr('maze_rl.data.download_file', fake_download)
    output = tmp_path / 'processed'
    result = prepare_data(output)
    assert result['statistics']['train']['cross_split_map_removed'] == 1
    train = read_jsonl(output / 'train.jsonl')
    assert len(train) == 1
    np.testing.assert_allclose(train[0]['choice'], [0, .5, .5, 0])
    groups = {split: {r['group'] for r in read_jsonl(output / f'{split}.jsonl')} for split in splits}
    for i, a in enumerate(splits):
        for b in splits[i+1:]:
            assert groups[a].isdisjoint(groups[b])


def test_frozen_generated_cohorts_are_disjoint_and_training_seed_independent(tmp_path):
    spec = MazeSpec(4, (), (0, 0), (3, 3))
    for split in ('train', 'dev', 'calibration', 'test', 'ood'):
        (tmp_path / f'{split}.jsonl').write_text(json.dumps({'group': spec.group_key()}) + '\n')
    config = {'eval_seed': 13, 'eval_episodes': 6, 'training_sizes': [4],
              'wall_fraction': .25, 'seed': 17}
    first = frozen_cohorts(config, tmp_path)
    second = frozen_cohorts({**config, 'seed': 43}, tmp_path)
    assert first == second
    keys = [{s.group_key() for s in specs} for specs in first.values()]
    assert all(len(k) == 6 and spec.group_key() not in k for k in keys)
    assert keys[0].isdisjoint(keys[1]) and keys[0].isdisjoint(keys[2]) and keys[1].isdisjoint(keys[2])
