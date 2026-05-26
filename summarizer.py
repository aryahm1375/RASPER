import copy
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def get_best_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class NoteSummarizerPPO(nn.Module):
    def __init__(
        self,
        base_model_name="/gemma",
        policy_lora_path="/gemma",
        ref_lora_path="/home/a053h213/PycharmProjects/EHRLLMGraph/MortalityPrediction/lora_check_point_2",
        device: Optional[str] = None,
        max_input_length: int = 6000,
        max_new_tokens: int = 250,
        generation_batch_size: int = 8,
        temperature: float = 0.2,
        top_p: float = 0.95,
        use_bfloat16: bool = True,
        ppo_lr: float = 1e-5,
        clip_eps: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        kl_coef: float = 0.02,
        max_grad_norm: float = 1.0,
    ):
        super().__init__()

        self.device = device or get_best_device()
        self.max_input_length = max_input_length
        self.max_new_tokens = max_new_tokens
        self.generation_batch_size = generation_batch_size
        self.temperature = temperature
        self.top_p = top_p

        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.kl_coef = kl_coef
        self.max_grad_norm = max_grad_norm

        if self.device == "cuda":
            torch_dtype = torch.bfloat16 if use_bfloat16 else torch.float16
        else:
            torch_dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_name,
            use_fast=True,
        )

        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})

        self.tokenizer.padding_side = "left"

        policy_base = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch_dtype,
        )

        if len(self.tokenizer) > policy_base.get_input_embeddings().num_embeddings:
            policy_base.resize_token_embeddings(len(self.tokenizer))

        if policy_lora_path is not None:
            self.policy = PeftModel.from_pretrained(
                policy_base, policy_lora_path, is_trainable=True
            )
        else:
            self.policy = policy_base

        self.policy.to(self.device)
        self.policy.config.pad_token_id = self.tokenizer.pad_token_id
        if hasattr(self.policy.config, "use_cache"):
            self.policy.config.use_cache = True
        if hasattr(self.policy, "base_model") and hasattr(self.policy.base_model.config, "use_cache"):
            self.policy.base_model.config.use_cache = True

        ref_base = AutoModelForCausalLM.from_pretrained(
            "/gemma",
            torch_dtype=torch_dtype,
        )

        if len(self.tokenizer) > ref_base.get_input_embeddings().num_embeddings:
            ref_base.resize_token_embeddings(len(self.tokenizer))

        # keep passed ref_lora_path; do not overwrite it
        self.ref_policy = PeftModel.from_pretrained(ref_base, "/MortalityPrediction/lora_check_point_2")

        self.ref_policy.to(self.device)
        self.ref_policy.config.pad_token_id = self.tokenizer.pad_token_id
        self.ref_policy.eval()
        for p in self.ref_policy.parameters():
            p.requires_grad = False

        hidden_size = self.policy.config.hidden_size
        self.value_head = nn.Linear(hidden_size, 1).to(self.device)

        trainable_params = [p for p in self.policy.parameters() if p.requires_grad]
        trainable_params += list(self.value_head.parameters())

        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=ppo_lr,
        )

    @staticmethod
    def _flatten_notes_with_patient_map(batch_notes: List[List[str]]):
        flat_notes = []
        flat_patient_idx = []
        for patient_idx, patient_notes in enumerate(batch_notes):
            for note in patient_notes:
                flat_notes.append("" if note is None else str(note))
                flat_patient_idx.append(patient_idx)
        return flat_notes, flat_patient_idx

    @staticmethod
    def _restore_shape(flat_items: List[Any], batch_notes: List[List[str]]) -> List[List[Any]]:
        out = []
        idx = 0
        for patient_notes in batch_notes:
            n = len(patient_notes)
            out.append(flat_items[idx: idx + n])
            idx += n
        return out

    @staticmethod
    def _chunk_list(items: List[Any], chunk_size: int) -> List[List[Any]]:
        return [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]

    @staticmethod
    def _build_prompt(note: str) -> str:
        note = "" if note is None else str(note).strip()
        return (
            "You are a medical researcher. Summarize the following clinical note into a concise, "
            "high-signal summary for downstream prediction. Keep important diagnoses, medications, "
            "major findings, treatments, procedures, and time-relevant clinical facts. Avoid fluff, "
            "duplication, and formatting noise.\n\n"
            f"Clinical note:\n{note}\n\n"
            "Summary:\n"
        )

    @torch.no_grad()
    def _batched_generate_chunk(
        self,
        notes_chunk: List[str],
        patient_idx_chunk: List[int],
    ) -> List[Dict[str, Any]]:
        prompts = [self._build_prompt(note) for note in notes_chunk]

        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_input_length,
        )

        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        prompt_lens = attention_mask.sum(dim=1)

        generated = self.policy.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            top_p=self.top_p,
            temperature=self.temperature,
            num_beams=1,
            use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=False,
        )

        results = []

        for i in range(generated.size(0)):
            full_input_ids = generated[i:i + 1].detach().clone()
            full_attention_mask = torch.ones_like(full_input_ids, device=self.device)
            prompt_len = int(prompt_lens[i].item())

            gen_ids = full_input_ids[:, prompt_len:]
            summary_text = self.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
            if len(summary_text) == 0:
                summary_text = "No salient clinical summary."

            old_logprobs, _, _ = self._forward_logprobs_and_values(
                full_input_ids=full_input_ids,
                full_attention_mask=full_attention_mask,
                prompt_len=prompt_len,
            )

            results.append(
                {
                    "patient_idx": int(patient_idx_chunk[i]),
                    "prompt": prompts[i],
                    "prompt_len": prompt_len,
                    "full_input_ids": full_input_ids,
                    "full_attention_mask": full_attention_mask,
                    "generated_ids": gen_ids.detach().clone(),
                    "old_logprobs": old_logprobs.detach().clone(),
                    "summary": summary_text,
                }
            )

        return results

    def generate_batch(self, batch_notes: List[List[str]]) -> Dict[str, Any]:
        flat_notes, flat_patient_idx = self._flatten_notes_with_patient_map(batch_notes)

        if len(flat_notes) == 0:
            return {
                "summaries": self._restore_shape([], batch_notes),
                "rl_state": {
                    "samples": [],
                    "num_sequences": 0,
                },
            }

        all_samples = []
        all_summaries = []

        note_chunks = self._chunk_list(flat_notes, self.generation_batch_size)
        patient_chunks = self._chunk_list(flat_patient_idx, self.generation_batch_size)

        for notes_chunk, patient_idx_chunk in zip(note_chunks, patient_chunks):
            chunk_samples = self._batched_generate_chunk(notes_chunk, patient_idx_chunk)
            all_samples.extend(chunk_samples)
            all_summaries.extend([x["summary"] for x in chunk_samples])

        return {
            "summaries": self._restore_shape(all_summaries, batch_notes),
            "rl_state": {
                "samples": all_samples,
                "num_sequences": len(all_samples),
            },
        }

    def _forward_logprobs_and_values(
        self,
        full_input_ids: torch.Tensor,
        full_attention_mask: torch.Tensor,
        prompt_len: int,
    ):
        outputs = self.policy(
            input_ids=full_input_ids,
            attention_mask=full_attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        logits = outputs.logits
        last_hidden = outputs.hidden_states[-1]
        last_hidden_for_value = last_hidden.to(self.value_head.weight.dtype)
        values = self.value_head(last_hidden_for_value).squeeze(-1)

        gen_len = full_input_ids.size(1) - prompt_len
        if gen_len <= 0:
            empty = torch.zeros(0, device=self.device)
            return empty, empty, empty

        token_ids = full_input_ids[:, prompt_len:]
        pred_logits = logits[:, prompt_len - 1:-1, :]
        log_probs = torch.log_softmax(pred_logits, dim=-1)

        chosen_logprobs = log_probs.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1).squeeze(0)
        chosen_values = values[:, prompt_len - 1:-1].squeeze(0)
        entropy = -(torch.softmax(pred_logits, dim=-1) * log_probs).sum(dim=-1).squeeze(0)

        return chosen_logprobs, chosen_values, entropy

    def _reference_logprobs(
        self,
        full_input_ids: torch.Tensor,
        full_attention_mask: torch.Tensor,
        prompt_len: int,
    ):
        with torch.no_grad():
            outputs = self.ref_policy(
                input_ids=full_input_ids,
                attention_mask=full_attention_mask,
                return_dict=True,
            )
            logits = outputs.logits

            gen_len = full_input_ids.size(1) - prompt_len
            if gen_len <= 0:
                return torch.zeros(0, device=self.device)

            token_ids = full_input_ids[:, prompt_len:]
            pred_logits = logits[:, prompt_len - 1:-1, :]
            log_probs = torch.log_softmax(pred_logits, dim=-1)
            ref_logprobs = log_probs.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1).squeeze(0)

        return ref_logprobs

    def ppo_step(self, rl_state: Dict[str, Any], patient_rewards: List[float]) -> Dict[str, float]:
        """
        patient_rewards: length = batch_size (one reward per patient)
        Each generated note uses the reward of its patient.
        """
        if rl_state is None or not rl_state.get("samples"):
            return {
                "ppo_loss": 0.0,
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "kl": 0.0,
            }
        reward_arr = np.asarray(patient_rewards, dtype=np.float32)
        reward_arr = (reward_arr - reward_arr.mean()) / (reward_arr.std() + 1e-8)
        reward_arr = np.clip(reward_arr, -2.0, 2.0)
        patient_rewards = reward_arr.tolist()

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_kl = 0.0
        total_loss = 0.0
        used = 0

        self.optimizer.zero_grad(set_to_none=True)

        for sample in rl_state["samples"]:
            patient_idx = int(sample["patient_idx"])
            reward_value = float(patient_rewards[patient_idx])
            reward_t = torch.tensor(reward_value, dtype=torch.float32, device=self.device)

            full_input_ids = sample["full_input_ids"].to(self.device)
            full_attention_mask = sample["full_attention_mask"].to(self.device)
            prompt_len = int(sample["prompt_len"])
            old_logprobs = sample["old_logprobs"].to(self.device)

            if old_logprobs.numel() == 0:
                continue

            new_logprobs, values, entropy = self._forward_logprobs_and_values(
                full_input_ids=full_input_ids,
                full_attention_mask=full_attention_mask,
                prompt_len=prompt_len,
            )

            ref_logprobs = self._reference_logprobs(
                full_input_ids=full_input_ids,
                full_attention_mask=full_attention_mask,
                prompt_len=prompt_len,
            )

            seq_reward = reward_t.expand_as(new_logprobs)
            advantages = seq_reward - values.detach()

            ratio = torch.exp(new_logprobs - old_logprobs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            value_target = seq_reward
            value_loss = F.mse_loss(values, value_target)

            entropy_bonus = entropy.mean()
            kl = (new_logprobs - ref_logprobs).mean()

            loss = (
                policy_loss
                + self.value_coef * value_loss
                - self.entropy_coef * entropy_bonus
                + self.kl_coef * kl
            )
            loss.backward()

            total_policy_loss += float(policy_loss.detach().cpu().item())
            total_value_loss += float(value_loss.detach().cpu().item())
            total_entropy += float(entropy_bonus.detach().cpu().item())
            total_kl += float(kl.detach().cpu().item())
            total_loss += float(loss.detach().cpu().item())
            used += 1

        if used == 0:
            self.optimizer.zero_grad(set_to_none=True)
            return {
                "ppo_loss": 0.0,
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "kl": 0.0,
            }

        torch.nn.utils.clip_grad_norm_(
            [p for p in self.policy.parameters() if p.requires_grad] + list(self.value_head.parameters()),
            self.max_grad_norm,
        )

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        denom = float(max(used, 1))
        return {
            "ppo_loss": total_loss / denom,
            "policy_loss": total_policy_loss / denom,
            "value_loss": total_value_loss / denom,
            "entropy": total_entropy / denom,
            "kl": total_kl / denom,
        }