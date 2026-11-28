import contextlib
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import get_cosine_schedule_with_warmup

from engine.prompt_builder import build_turn_messages, format_chat_prompt
from engine.utils import JsonlWriter, now_iso
from src.pipeline.rollout_manager import RolloutManager, build_training_samples
from src.rewards.archive import ArchiveEntry, ContrastiveArchive
from src.trainers.losses import (
    dpo_loss,
    gather_completion_logprobs,
    grpo_loss,
    masked_sequence_logprob,
)


@dataclass
class TrainerMetrics:
    step: int
    loss: float
    num_samples: int
    mean_reward: float
    mean_speedup: float
    best_speedup: float
    optimizer_steps: int
    grpo_loss: float = 0.0
    dpo_loss: float = 0.0
    zero_advantage_groups: int = 0
    scored_pair_groups: int = 0
    single_example_groups: int = 0
    reference_fallback_groups: int = 0
    status_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "loss": self.loss,
            "grpo_loss": self.grpo_loss,
            "dpo_loss": self.dpo_loss,
            "num_samples": self.num_samples,
            "mean_reward": self.mean_reward,
            "mean_speedup": self.mean_speedup,
            "best_speedup": self.best_speedup,
            "optimizer_steps": self.optimizer_steps,
            "zero_advantage_groups": self.zero_advantage_groups,
            "scored_pair_groups": self.scored_pair_groups,
            "single_example_groups": self.single_example_groups,
            "reference_fallback_groups": self.reference_fallback_groups,
            "status_counts": self.status_counts,
            # Fraction of turns rejected for copying a prompt example.
            "copy_rate": (
                self.status_counts.get("copied_example", 0) / sum(self.status_counts.values())
                if self.status_counts
                else 0.0
            ),
            "timestamp": now_iso(),
        }


class MultiTurnGRPOTrainer:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        rollout_manager: RolloutManager,
        config: Any,
        output_dir: str,
        archive: Optional[ContrastiveArchive] = None,
        reference_model: Optional[Any] = None,
        enable_contrastive: bool = False,
        prompt_mode: str = "reference_only",
    ) -> None:
        self.model = model
        self.prompt_mode = prompt_mode
        self.tokenizer = tokenizer
        self.rollout_manager = rollout_manager
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.archive = archive
        self.reference_model = reference_model
        self.enable_contrastive = enable_contrastive
        self.device = next(model.parameters()).device
        self.metrics_writer = JsonlWriter(str(self.output_dir / "train_metrics.jsonl"))

        trainable = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        if not trainable:
            raise ValueError("No trainable parameters found. Check the LoRA adapter configuration.")
        optimizer_cls = torch.optim.AdamW
        if self.device.type == "cuda" and getattr(config, "load_in_4bit", False):
            try:
                import bitsandbytes as bnb

                optimizer_cls = bnb.optim.PagedAdamW8bit
            except ImportError:
                optimizer_cls = torch.optim.AdamW
        self.optimizer = optimizer_cls(
            trainable,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        steps_per_rollout = max(
            1,
            (config.num_turns * config.effective_group_size() * config.tasks_per_step)
            // max(1, config.per_device_train_batch_size * config.gradient_accumulation_steps),
        )
        total_steps = max(1, config.max_steps * steps_per_rollout)
        warmup_steps = int(total_steps * config.warmup_ratio)
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        self.use_amp = bool(config.bf16 or config.fp16)
        self.amp_dtype = None
        if config.bf16:
            self.amp_dtype = torch.bfloat16
        elif config.fp16:
            self.amp_dtype = torch.float16
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=bool(config.fp16))
        except (AttributeError, TypeError):
            self.scaler = torch.cuda.amp.GradScaler(enabled=bool(config.fp16))
        self.global_step = 0
        self._contrastive_warned = False
        self._last_grpo_loss = 0.0
        self._last_dpo_loss = 0.0

    def _autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype)

    def _pad_sequences(self, sequences: List[List[int]]) -> Dict[str, Any]:
        pad_id = self.tokenizer.pad_token_id
        max_length = max(len(sequence) for sequence in sequences)
        input_ids = torch.full(
            (len(sequences), max_length),
            pad_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros((len(sequences), max_length), dtype=torch.long)
        for row, sequence in enumerate(sequences):
            input_ids[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
            attention_mask[row, : len(sequence)] = 1
        return {
            "input_ids": input_ids.to(self.device),
            "attention_mask": attention_mask.to(self.device),
        }

    def _collate(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        sequences = [sample["input_ids"] for sample in samples]
        padded = self._pad_sequences(sequences)
        max_completion = max(sample["completion_length"] for sample in samples)
        old_logprobs = torch.zeros(
            (len(samples), max_completion),
            dtype=torch.float32,
            device=self.device,
        )
        completion_mask = torch.zeros(
            (len(samples), max_completion),
            dtype=torch.float32,
            device=self.device,
        )
        for row, sample in enumerate(samples):
            length = sample["completion_length"]
            old_logprobs[row, :length] = torch.tensor(
                sample["old_logprobs"],
                dtype=torch.float32,
                device=self.device,
            )
            completion_mask[row, :length] = 1.0
        padded["prompt_lengths"] = [sample["prompt_length"] for sample in samples]
        padded["completion_lengths"] = [sample["completion_length"] for sample in samples]
        padded["old_logprobs"] = old_logprobs
        padded["completion_mask"] = completion_mask
        padded["advantages"] = torch.tensor(
            [sample["advantage"] for sample in samples],
            dtype=torch.float32,
            device=self.device,
        )
        return padded

    def _model_logits(
        self,
        model: Any,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        keep_last: int,
    ) -> torch.Tensor:
        # transformers >= 4.50 names this `logits_to_keep`. The old
        # `num_logits_to_keep` is swallowed by **kwargs and silently ignored,
        # which materializes full-vocabulary logits for every token: ~5 GB
        # for a 4k-token pair on Qwen3, enough to OOM a 24 GB card.
        try:
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                logits_to_keep=max(1, keep_last),
            )
        except TypeError:
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
        return outputs.logits

    def _compute_loss(self, batch: Dict[str, Any]) -> torch.Tensor:
        keep_last = int(batch["input_ids"].shape[1]) - min(batch["prompt_lengths"]) + 1
        with self._autocast():
            logits = self._model_logits(
                self.model,
                batch["input_ids"],
                batch["attention_mask"],
                keep_last,
            )
        logit_offset = int(batch["input_ids"].shape[1] - logits.shape[1])
        if logit_offset < 0:
            raise ValueError(
                f"Logit alignment mismatch: input_ids={tuple(batch['input_ids'].shape)}, "
                f"logits={tuple(logits.shape)}, keep_last={keep_last}"
            )
        new_logprobs, mask = gather_completion_logprobs(
            logits,
            batch["input_ids"],
            batch["prompt_lengths"],
            batch["completion_lengths"],
            logit_offset=logit_offset,
        )
        if new_logprobs.shape != batch["old_logprobs"].shape:
            raise ValueError(
                f"Logprob shape mismatch: {new_logprobs.shape} vs {batch['old_logprobs'].shape}"
            )
        loss = grpo_loss(
            new_logprobs,
            batch["old_logprobs"],
            batch["advantages"],
            mask,
            epsilon_low=self.config.epsilon,
            epsilon_high=self.config.epsilon_high,
            loss_type=self.config.loss_type,
            l_norm=float(self.config.dr_grpo_l_norm),
        )
        return loss

    def _code_completion(self, entry: ArchiveEntry) -> str:
        raw = str(entry.metadata.get("raw_completion", "")).strip()
        if raw:
            return raw
        return f"```cpp\n{entry.code}\n```"

    def _prompt_ids_for(self, task_id: str, entry: ArchiveEntry) -> List[int]:
        """Token ids of the prompt `entry` was sampled from.

        Rollout entries store their exact prompt. Teacher entries were never
        sampled from a prompt, so they use the turn-0 prompt. Over-long
        prompts keep their tail (assistant header and newest feedback).
        """
        prompt_text = str(entry.metadata.get("prompt_text", "")) or format_chat_prompt(
            self.tokenizer,
            build_turn_messages(
                task_id,
                mode=self.prompt_mode,
                allow_holdout_teachers=False,
            ),
        )
        ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        return list(ids[-self.config.max_prompt_length:])

    def _encode_single(
        self, task_id: str, entry: ArchiveEntry
    ) -> Optional[Dict[str, Any]]:
        prompt_ids = self._prompt_ids_for(task_id, entry)
        completion_ids = self.tokenizer(
            self._code_completion(entry),
            add_special_tokens=False,
            truncation=True,
            max_length=self.config.max_completion_length,
        )["input_ids"]
        if not prompt_ids or not completion_ids:
            return None
        padded = self._pad_sequences([prompt_ids + list(completion_ids)])
        padded["prompt_lengths"] = [len(prompt_ids)]
        padded["completion_lengths"] = [len(completion_ids)]
        return padded

    def _encode_pair(
        self, task_id: str, winner: ArchiveEntry, loser: ArchiveEntry
    ) -> Optional[Dict[str, Any]]:
        winner_prompt = self._prompt_ids_for(task_id, winner)
        loser_prompt = self._prompt_ids_for(task_id, loser)
        winner_ids = self.tokenizer(
            self._code_completion(winner),
            add_special_tokens=False,
            truncation=True,
            max_length=self.config.max_completion_length,
        )["input_ids"]
        loser_ids = self.tokenizer(
            self._code_completion(loser),
            add_special_tokens=False,
            truncation=True,
            max_length=self.config.max_completion_length,
        )["input_ids"]
        if not winner_prompt or not loser_prompt or not winner_ids or not loser_ids:
            return None
        sequences = [winner_prompt + list(winner_ids), loser_prompt + list(loser_ids)]
        padded = self._pad_sequences(sequences)
        padded["prompt_lengths"] = [len(winner_prompt), len(loser_prompt)]
        padded["completion_lengths"] = [len(winner_ids), len(loser_ids)]
        return padded

    @contextlib.contextmanager
    def _reference_context(self):
        if self.reference_model is not None:
            yield
            return
        peft_config = getattr(self.model, "peft_config", {})
        if "sft" in peft_config and hasattr(self.model, "set_adapter"):
            active = self.model.active_adapter
            self.model.set_adapter("sft")
            try:
                yield
            finally:
                self.model.set_adapter(active)
            return
        disable = getattr(self.model, "disable_adapter", None)
        if disable is not None:
            with disable():
                yield
            return
        raise RuntimeError("No reference policy is available for contrastive training.")

    def _forward_sequence_logprob(self, batch: Dict[str, Any], use_reference: bool) -> torch.Tensor:
        model = (
            self.reference_model
            if use_reference and self.reference_model is not None
            else self.model
        )
        context = self._reference_context() if use_reference else contextlib.nullcontext()
        was_training = model.training
        if use_reference:
            model.eval()
        try:
            with torch.set_grad_enabled(not use_reference):
                with context:
                    keep_last = (
                        int(batch["input_ids"].shape[1]) - min(batch["prompt_lengths"]) + 1
                    )
                    with self._autocast():
                        logits = self._model_logits(
                            model,
                            batch["input_ids"],
                            batch["attention_mask"],
                            keep_last,
                        )
                    logit_offset = int(batch["input_ids"].shape[1] - logits.shape[1])
                    logprob = masked_sequence_logprob(
                        logits,
                        batch["input_ids"],
                        batch["prompt_lengths"],
                        batch["completion_lengths"],
                        logit_offset=logit_offset,
                    )
        finally:
            if use_reference:
                model.train(was_training)
        return logprob

    def _contrastive_loss(self) -> Optional[torch.Tensor]:
        if self.reference_model is None and not hasattr(self.model, "disable_adapter"):
            if not self._contrastive_warned:
                print("Contrastive loss disabled: no reference policy or PEFT adapter.")
                self._contrastive_warned = True
            return None
        pairs = self.archive.all_pairs(
            max_pairs=self.config.contrastive_pairs_per_step,
            seed=self.global_step,
        )
        losses = []
        for task_id, winner, loser in pairs:
            batch = self._encode_pair(task_id, winner, loser)
            if batch is None:
                continue
            policy_logp = self._forward_sequence_logprob(batch, use_reference=False)
            reference_logp = self._forward_sequence_logprob(batch, use_reference=True)
            losses.append(
                dpo_loss(
                    policy_logp[0],
                    policy_logp[1],
                    reference_logp[0].detach(),
                    reference_logp[1].detach(),
                    beta=self.config.pairwise_beta,
                )
            )
        if not losses:
            return None
        return torch.stack(losses).mean()

    def _backward_contrastive_loss(self) -> Optional[float]:
        """Exact DPO gradient via per-sequence (batch=1) forward + per-pair backward.

        Materializes at most one sequence's autograd graph at a time instead of
        2 * contrastive_pairs_per_step graphs simultaneously, cutting peak VRAM
        by ~6x while producing mathematically identical gradients.
        """
        if self.reference_model is None and not hasattr(self.model, "disable_adapter"):
            if not self._contrastive_warned:
                print("Contrastive loss disabled: no reference policy or PEFT adapter.")
                self._contrastive_warned = True
            return None
        raw_pairs = self.archive.all_pairs(
            max_pairs=self.config.contrastive_pairs_per_step,
            seed=self.global_step,
        )
        encoded = []
        for task_id, winner, loser in raw_pairs:
            w_batch = self._encode_single(task_id, winner)
            l_batch = self._encode_single(task_id, loser)
            if w_batch is not None and l_batch is not None:
                encoded.append((w_batch, l_batch))
        if not encoded:
            return None

        scale = self.config.pairwise_margin_weight / float(len(encoded))
        total_weighted_loss = 0.0
        beta = float(self.config.pairwise_beta)
        for w_batch, l_batch in encoded:
            ref_w = self._forward_sequence_logprob(w_batch, use_reference=True)[0].detach()
            ref_l = self._forward_sequence_logprob(l_batch, use_reference=True)[0].detach()

            # First pass without grad to compute exact DPO scalar weight dL/d(margin).
            with torch.no_grad():
                pol_w_val = self._forward_sequence_logprob(w_batch, use_reference=False)[0]
                pol_l_val = self._forward_sequence_logprob(l_batch, use_reference=False)[0]
                margin_logits = beta * ((pol_w_val - pol_l_val) - (ref_w - ref_l))
                pair_loss = float((-torch.nn.functional.logsigmoid(margin_logits)).item())
                # d(-log(sigmoid(beta * m)))/dm = -beta * sigmoid(-beta * m)
                coeff = float((beta * torch.sigmoid(-margin_logits)).item())
            total_weighted_loss += scale * pair_loss

            # Backward winner and loser one sequence at a time (peak graph = 1 seq).
            w_obj = -scale * coeff * self._forward_sequence_logprob(w_batch, use_reference=False)[0]
            if self.scaler.is_enabled():
                self.scaler.scale(w_obj).backward()
            else:
                w_obj.backward()
            del w_obj

            l_obj = scale * coeff * self._forward_sequence_logprob(l_batch, use_reference=False)[0]
            if self.scaler.is_enabled():
                self.scaler.scale(l_obj).backward()
            else:
                l_obj.backward()
            del l_obj, w_batch, l_batch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return total_weighted_loss

    def _has_active_contrastive_pairs(self) -> bool:
        if not (
            self.enable_contrastive
            and self.config.enable_cross_trajectory_anchors
            and self.archive is not None
            and self.config.pairwise_margin_weight > 0
        ):
            return False
        if self.reference_model is None and not hasattr(self.model, "disable_adapter"):
            return False
        return bool(self.archive.all_pairs(max_pairs=1, seed=self.global_step))

    def _step_optimizer(self) -> None:
        if self.scaler.is_enabled():
            self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in self.model.parameters() if parameter.requires_grad],
            self.config.max_grad_norm,
        )
        if self.scaler.is_enabled():
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)

    def _train_samples(self, samples: List[Dict[str, Any]], step: int) -> Tuple[float, int]:
        self._last_grpo_loss = 0.0
        self._last_dpo_loss = 0.0
        if not samples:
            return 0.0, 0
        rng = random.Random(self.config.seed + step)
        rng.shuffle(samples)
        batch_size = max(1, int(self.config.per_device_train_batch_size))
        accumulation = max(1, int(self.config.gradient_accumulation_steps))
        has_contrastive = self._has_active_contrastive_pairs()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_grpo_loss = 0.0
        loss_count = 0
        optimizer_steps = 0
        accumulated = 0
        for index in range(0, len(samples), batch_size):
            batch_samples = samples[index : index + batch_size]
            all_zero_adv = all(abs(float(s["advantage"])) < 1e-8 for s in batch_samples)
            if not all_zero_adv:
                batch = self._collate(batch_samples)
                loss = self._compute_loss(batch)
                loss_value = float(loss.detach().item())
                total_grpo_loss += loss_value
                loss_count += 1
                scaled_loss = loss / accumulation
                if self.scaler.is_enabled():
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                del batch, loss, scaled_loss
                accumulated += 1

            should_step = accumulated > 0 and accumulated % accumulation == 0
            is_last = index + batch_size >= len(samples)
            if should_step:
                self._step_optimizer()
                optimizer_steps += 1
                accumulated = 0
            elif is_last and accumulated > 0 and not has_contrastive:
                self._step_optimizer()
                optimizer_steps += 1
                accumulated = 0

        # Apply the archive contrastive DPO loss once per rollout step, not per micro-batch.
        dpo_value = 0.0
        if has_contrastive:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            dpo_res = self._backward_contrastive_loss()
            if dpo_res is not None:
                dpo_value = dpo_res
                accumulated += 1

        if accumulated > 0:
            self._step_optimizer()
            optimizer_steps += 1
        avg_grpo = total_grpo_loss / max(1, loss_count)
        self._last_grpo_loss = avg_grpo
        self._last_dpo_loss = dpo_value
        return avg_grpo + dpo_value, optimizer_steps

    def save_checkpoint(self, step: int) -> None:
        checkpoint_dir = self.output_dir / f"checkpoint-{step}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        # Save only the RL adapter at checkpoint root when multiple adapters exist.
        if hasattr(self.model, "peft_config") and "rl" in self.model.peft_config:
            from peft import get_peft_model_state_dict
            from safetensors.torch import save_file

            rl_state = get_peft_model_state_dict(self.model, adapter_name="rl")
            save_file(rl_state, checkpoint_dir / "adapter_model.safetensors")
            self.model.peft_config["rl"].save_pretrained(str(checkpoint_dir))
        else:
            self.model.save_pretrained(checkpoint_dir)
        self.tokenizer.save_pretrained(checkpoint_dir)
        torch.save(
            {
                "step": step,
                "global_step": self.global_step,
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            checkpoint_dir / "trainer_state.pt",
        )
        self.config.to_yaml(str(checkpoint_dir / "config.yaml"))
        checkpoints = sorted(
            [path for path in self.output_dir.glob("checkpoint-*") if path.is_dir()],
            key=lambda path: int(path.name.split("-")[-1]),
        )
        while len(checkpoints) > self.config.save_total_limit:
            shutil.rmtree(checkpoints.pop(0), ignore_errors=True)
        print(f"Saved checkpoint to {checkpoint_dir}")

    def resume_from_checkpoint(self, checkpoint_dir: str) -> None:
        state_path = Path(checkpoint_dir) / "trainer_state.pt"
        if not state_path.exists():
            raise FileNotFoundError(f"Missing trainer state: {state_path}")
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        self.global_step = int(state.get("global_step", state.get("step", 0)))
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if state.get("torch_rng") is not None:
            torch.set_rng_state(state["torch_rng"])
        if state.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"Resumed optimizer state from {checkpoint_dir} at step {self.global_step}")

    def _summarize(
        self,
        trajectories: List[Any],
        sample_count: int,
        loss: float,
        optimizer_steps: int,
        step: int,
    ) -> TrainerMetrics:
        rewards = [step.reward for trajectory in trajectories for step in trajectory.steps]
        speedups = [
            step.speedup
            for trajectory in trajectories
            for step in trajectory.steps
            if step.response.correct and step.response.stable
        ]
        status_counts: Dict[str, int] = {}
        groups: Dict[Tuple[str, int], List[Any]] = {}
        task_scored_counts: Dict[str, int] = {}
        for trajectory in trajectories:
            if trajectory.task_id not in task_scored_counts:
                task_scored_counts[trajectory.task_id] = int(
                    trajectory.metadata.get("scored_examples_count", 0)
                )
            for turn in trajectory.steps:
                status_counts[turn.status] = status_counts.get(turn.status, 0) + 1
                groups.setdefault((trajectory.task_id, turn.turn_index), []).append(turn)

        zero_advantage_groups = sum(
            1
            for group_steps in groups.values()
            if group_steps and all(abs(float(s.advantage)) < 1e-8 for s in group_steps)
        )
        scored_pair_groups = sum(1 for c in task_scored_counts.values() if c >= 2)
        single_example_groups = sum(1 for c in task_scored_counts.values() if c == 1)
        reference_fallback_groups = sum(1 for c in task_scored_counts.values() if c == 0)

        return TrainerMetrics(
            step=step,
            loss=loss,
            grpo_loss=self._last_grpo_loss,
            dpo_loss=self._last_dpo_loss,
            num_samples=sample_count,
            mean_reward=sum(rewards) / len(rewards) if rewards else 0.0,
            mean_speedup=sum(speedups) / len(speedups) if speedups else 0.0,
            best_speedup=max(speedups) if speedups else 0.0,
            optimizer_steps=optimizer_steps,
            zero_advantage_groups=zero_advantage_groups,
            scored_pair_groups=scored_pair_groups,
            single_example_groups=single_example_groups,
            reference_fallback_groups=reference_fallback_groups,
            status_counts=status_counts,
        )

    def train(self) -> List[TrainerMetrics]:
        self.config.validate()
        self.model.config.use_cache = False
        metrics_history: List[TrainerMetrics] = []
        if self.config.max_steps <= 0:
            return metrics_history
        tasks = list(self.config.training_tasks)
        for step in range(self.global_step, self.config.max_steps):
            task_ids = [
                tasks[(step * self.config.tasks_per_step + index) % len(tasks)]
                for index in range(self.config.tasks_per_step)
            ]
            trajectories = self.rollout_manager.collect(
                task_ids,
                prompt_mode=self.prompt_mode,
                group_size=self.config.effective_group_size(),
                num_turns=self.config.num_turns,
                do_sample=True,
            )
            samples = build_training_samples(trajectories)
            loss, optimizer_steps = self._train_samples(samples, step)
            metrics = self._summarize(trajectories, len(samples), loss, optimizer_steps, step)
            metrics_history.append(metrics)
            self.metrics_writer.write(metrics.to_dict())
            print(
                f"step {step} loss={metrics.loss:.4f} samples={metrics.num_samples} "
                f"reward={metrics.mean_reward:.3f} speedup={metrics.mean_speedup:.2f} "
                f"best={metrics.best_speedup:.2f}"
            )
            if self.archive is not None:
                self.archive.save()
            self.global_step = step + 1
            if self.config.save_steps > 0 and self.global_step % self.config.save_steps == 0:
                self.save_checkpoint(self.global_step)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if self.config.save_steps <= 0 or self.global_step % self.config.save_steps != 0:
            self.save_checkpoint(self.global_step)
        return metrics_history


class ContrastiveRLTrainer(MultiTurnGRPOTrainer):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["enable_contrastive"] = True
        super().__init__(*args, **kwargs)
