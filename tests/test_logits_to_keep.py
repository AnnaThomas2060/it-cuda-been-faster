"""Training and rollout forward passes must ask the model for completion logits only."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from configs.grpo_config import ExperimentConfig  # noqa: E402
from src.pipeline.rollout_manager import RolloutManager  # noqa: E402
from src.trainers.multiturn_grpo import MultiTurnGRPOTrainer  # noqa: E402


class RecordingModel:
    """Mimics transformers' forward: named logits_to_keep, **kwargs swallow the rest."""

    def __init__(self):
        self.kwargs = None
        self.param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self.param])

    def __call__(self, input_ids, attention_mask, use_cache=True, logits_to_keep=0, **kwargs):
        self.kwargs = {"logits_to_keep": logits_to_keep, **kwargs}
        length = logits_to_keep or input_ids.shape[1]
        return SimpleNamespace(logits=torch.zeros(input_ids.shape[0], length, 11))


def test_only_completion_logits_are_requested_in_trainer():
    model = RecordingModel()
    ids = torch.zeros(2, 4096, dtype=torch.long)
    logits = MultiTurnGRPOTrainer._model_logits(None, model, ids, torch.ones_like(ids), 1025)
    assert model.kwargs == {"logits_to_keep": 1025}  # not an ignored num_logits_to_keep
    assert logits.shape[1] == 1025


def test_only_completion_logits_are_requested_in_rollout_manager():
    model = RecordingModel()
    tokenizer = SimpleNamespace(pad_token="<pad>", eos_token="<eos>")
    cfg = ExperimentConfig(bf16=False, fp16=False)
    manager = RolloutManager(model, tokenizer, reward_engine=None, config=cfg)
    logprobs = manager._completion_logprobs([[1, 2, 3, 4]], [[5, 6, 7]])
    assert model.kwargs == {"logits_to_keep": 4}
    assert len(logprobs) == 1 and len(logprobs[0]) == 3
