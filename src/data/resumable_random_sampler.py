from __future__ import annotations

from collections.abc import Iterator, Sized

import torch
from torch.utils.data import Sampler


class ResumableRandomSampler(Sampler[int]):
    """Deterministic random sampler that can resume at an exact sample index.

    The permutation for each epoch is generated from ``seed + epoch``. The
    sampler stores only the epoch and the number of indices already yielded,
    rather than keeping a potentially large permutation in every checkpoint.

    Exact mid-epoch resumption requires a DataLoader with ``num_workers=0`` so
    that no future batches are prefetched beyond the last completed training
    step. This is also the project's current Windows-safe COCO configuration.
    """

    def __init__(
        self,
        data_source: Sized,
        *,
        seed: int = 42,
        epoch: int = 0,
        position: int = 0,
    ) -> None:
        if not isinstance(data_source, Sized):
            raise TypeError("data_source must be sized")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        if (
            isinstance(position, bool)
            or not isinstance(position, int)
            or position < 0
        ):
            raise ValueError("position must be a non-negative integer")

        self.data_source = data_source
        self.seed = seed
        self.epoch = epoch
        self.position = position

        if self.position > len(self.data_source):
            raise ValueError("position cannot exceed the dataset length")

    def __iter__(self) -> Iterator[int]:
        dataset_length = len(self.data_source)
        if dataset_length == 0:
            return

        # A checkpoint may have been taken immediately after the final sample
        # of an epoch, before DataLoader requested the next item and observed
        # StopIteration. In that case, advance exactly once before rebuilding
        # the next epoch's deterministic permutation.
        if self.position >= dataset_length:
            self.epoch += 1
            self.position = 0

        generator = torch.Generator(device="cpu")
        generator.manual_seed((self.seed + self.epoch) % (2**63 - 1))
        indices = torch.randperm(dataset_length, generator=generator).tolist()

        start_position = self.position
        for index_position in range(start_position, dataset_length):
            self.position = index_position + 1
            yield indices[index_position]

        self.epoch += 1
        self.position = 0

    def __len__(self) -> int:
        return max(0, len(self.data_source) - self.position)

    def state_dict(self) -> dict[str, int]:
        return {
            "seed": self.seed,
            "dataset_length": len(self.data_source),
            "epoch": self.epoch,
            "position": self.position,
        }

    def load_state_dict(self, state: dict[str, int]) -> None:
        if not isinstance(state, dict):
            raise TypeError("sampler state must be a dictionary")
        required = {"seed", "dataset_length", "epoch", "position"}
        missing = required - set(state)
        if missing:
            raise ValueError(f"sampler state is missing keys: {sorted(missing)}")

        if state["seed"] != self.seed:
            raise ValueError(
                f"sampler seed mismatch: checkpoint={state['seed']}, current={self.seed}"
            )
        if state["dataset_length"] != len(self.data_source):
            raise ValueError(
                "sampler dataset length mismatch: "
                f"checkpoint={state['dataset_length']}, current={len(self.data_source)}"
            )

        epoch = state["epoch"]
        position = state["position"]
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("checkpoint sampler epoch is invalid")
        if (
            isinstance(position, bool)
            or not isinstance(position, int)
            or not 0 <= position <= len(self.data_source)
        ):
            raise ValueError("checkpoint sampler position is invalid")

        self.epoch = epoch
        self.position = position
