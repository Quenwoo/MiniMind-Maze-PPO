import json

import pytest

from maze_rl.experiments import summarize


def test_summary_keeps_test_and_ood_separate_and_uses_recorded_variant(tmp_path):
    base = {"success_rate": .5, "mean_return": .2, "collision_rate": .1,
            "spl": .4, "noul_brier": .2, "noul_ece": .1}
    for seed, rate in ((17, .5), (29, 1.)):
        for name, split in (("eval_custom_name", "test"), ("eval_ood", "ood")):
            directory = tmp_path / f'seed_{seed}' / name
            directory.mkdir(parents=True)
            (directory / 'metrics.json').write_text(json.dumps({
                'variant': 'ppo', 'split': split,
                'generated_episodes': {**base, 'success_rate': rate if split == 'test' else 0}}))
    result = summarize(tmp_path)
    assert result['ppo']['seeds'] == 2
    assert result['ppo']['success_rate']['mean'] == .75
    assert result['ppo']['success_rate']['std'] == pytest.approx(.35355339059)
