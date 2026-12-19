from __future__ import annotations

import pytest

from src.data.resumable_random_sampler import ResumableRandomSampler


def test_sampler_is_deterministic_for_same_seed() -> None:
    data = list(range(100))
    first = list(ResumableRandomSampler(data, seed=123))
    second = list(ResumableRandomSampler(data, seed=123))

    assert first == second
    assert sorted(first) == data


def test_sampler_changes_order_between_epochs() -> None:
    data = list(range(100))
    sampler = ResumableRandomSampler(data, seed=123)

    first_epoch = list(iter(sampler))
    second_epoch = list(iter(sampler))

    assert sorted(first_epoch) == data
    assert sorted(second_epoch) == data
    assert first_epoch != second_epoch


def test_sampler_resumes_exactly_from_mid_epoch() -> None:
    data = list(range(257))
    uninterrupted = ResumableRandomSampler(data, seed=19)
    expected = list(iter(uninterrupted))

    interrupted = ResumableRandomSampler(data, seed=19)
    iterator = iter(interrupted)
    consumed = [next(iterator) for _ in range(73)]
    state = interrupted.state_dict()

    resumed = ResumableRandomSampler(data, seed=19)
    resumed.load_state_dict(state)
    remaining = list(iter(resumed))

    assert consumed + remaining == expected


def test_sampler_resumes_at_next_epoch_after_last_sample() -> None:
    data = list(range(17))
    uninterrupted = ResumableRandomSampler(data, seed=7)
    first_epoch = list(iter(uninterrupted))
    expected_second_epoch = list(iter(uninterrupted))

    interrupted = ResumableRandomSampler(data, seed=7)
    iterator = iter(interrupted)
    consumed = [next(iterator) for _ in range(len(data))]
    state = interrupted.state_dict()

    resumed = ResumableRandomSampler(data, seed=7)
    resumed.load_state_dict(state)
    actual_second_epoch = list(iter(resumed))

    assert consumed == first_epoch
    assert actual_second_epoch == expected_second_epoch


def test_sampler_rejects_dataset_length_mismatch() -> None:
    sampler = ResumableRandomSampler(list(range(10)), seed=7)
    state = sampler.state_dict()
    resumed = ResumableRandomSampler(list(range(11)), seed=7)

    with pytest.raises(ValueError, match="dataset length mismatch"):
        resumed.load_state_dict(state)


def test_sampler_rejects_seed_mismatch() -> None:
    sampler = ResumableRandomSampler(list(range(10)), seed=7)
    state = sampler.state_dict()
    resumed = ResumableRandomSampler(list(range(10)), seed=8)

    with pytest.raises(ValueError, match="seed mismatch"):
        resumed.load_state_dict(state)
