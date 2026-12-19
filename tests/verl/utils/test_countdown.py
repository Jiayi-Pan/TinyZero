import pytest

from verl.utils.reward_score.countdown import compute_score


@pytest.mark.parametrize('equation, numbers, target', [
    ('1.5 * 2', [1, 5, 2], 3),
    ('.5 * 8', [5, 8], 4),
    ('3 ** 2 * 5 - 7', [3, 2, 5, 7], 38),
    ('7 // 2', [7, 2], 3),
])
def test_unsupported_arithmetic_only_earns_format_score(equation, numbers, target):
    solution = f'Assistant: <answer>{equation}</answer>'
    truth = {'numbers': numbers, 'target': target}
    assert compute_score(solution, truth, format_score=0.25) == 0.25


@pytest.mark.parametrize('equation, numbers, target', [
    ('6 / (3 / 2)', [2, 3, 6], 4),
    ('12 * (5 - 3) + 5', [5, 3, 12, 5], 29),
])
def test_basic_arithmetic_still_earns_full_reward(equation, numbers, target):
    solution = f'<|im_start|>assistant\n<answer>{equation}</answer>'
    truth = {'numbers': numbers, 'target': target}
    assert compute_score(solution, truth) == 1.0
