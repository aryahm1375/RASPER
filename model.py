import copy
import os
from typing import Dict, List, Optional, Tuple
import hashlib

os.environ["CUDA_VISIBLE_DEVICES"] = "0,2"

import torch
import torch.nn as nn
import torch.nn.utils.rnn as rnn_utils

from transformers import (
    AutoModel,
    AutoTokenizer,
)
#        summarizer_lora_path: str = "/home/a053h213/PycharmProjects/EHRLLMGraph/MortalityPrediction/lora_check_point_2",

import pyhealth.models.retain
from pyhealth.datasets import SampleEHRDataset
from pyhealth.models import BaseModel

from summarizer import NoteSummarizerPPO


def get_module_device(module: nn.Module) -> torch.device:
    return next(module.parameters()).device


class RETAINLayer(nn.Module):
    def __init__(self, feature_size: int, dropout: float = 0.5):
        super(RETAINLayer, self).__init__()
        self.feature_size = feature_size
        self.dropout_layer = nn.Dropout(dropout)

        self.alpha_gru = nn.GRU(
            input_size=feature_size,
            hidden_size=feature_size,
            batch_first=True,
        )
        self.beta_gru = nn.GRU(
            input_size=feature_size,
            hidden_size=feature_size,
            batch_first=True,
        )

        self.alpha_li = nn.Linear(feature_size, 1)
        self.beta_li = nn.Linear(feature_size, feature_size)

    @staticmethod
    def reverse_x(input_tensor, lengths):
        reversed_input = input_tensor.new_zeros(input_tensor.size())
        for i, length in enumerate(lengths):
            reversed_input[i, :length] = input_tensor[i, :length].flip(dims=[0])
        return reversed_input

    @staticmethod
    def compute_alpha(rx, lengths, alpha_gru, alpha_li):
        packed_input = rnn_utils.pack_padded_sequence(
            rx,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        g, _ = alpha_gru(packed_input)
        g, _ = rnn_utils.pad_packed_sequence(g, batch_first=True)
        e = alpha_li(g)
        return torch.softmax(e, dim=1)

    @staticmethod
    def compute_beta(rx, lengths, beta_gru, beta_li):
        packed_input = rnn_utils.pack_padded_sequence(
            rx,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        h, _ = beta_gru(packed_input)
        h, _ = rnn_utils.pad_packed_sequence(h, batch_first=True)
        return torch.tanh(beta_li(h))

    def forward(self, x, mask=None):
        x = self.dropout_layer(x)
        batch_size = x.size(0)

        if mask is None:
            lengths = torch.full(
                size=(batch_size,),
                fill_value=x.size(1),
                dtype=torch.int64,
                device=x.device,
            )
        else:
            lengths = torch.sum(mask.int(), dim=-1).to(x.device)

        rx = self.reverse_x(x, lengths)
        attn_alpha = self.compute_alpha(rx, lengths, self.alpha_gru, self.alpha_li)
        attn_beta = self.compute_beta(rx, lengths, self.beta_gru, self.beta_li)
        c = attn_alpha * attn_beta * x
        c = torch.sum(c, dim=1)
        return c


class RETAIN_LLM_SoftPrompt(nn.Module):
    def __init__(
        self,
        llm_model_name: str = "gpt2",
        patient_emb_dim: int = 256,
        soft_prompt_len: int = 5,
        freeze_llm: bool = True,
        max_length: int = 512,
    ):
        super(RETAIN_LLM_SoftPrompt, self).__init__()

        self.llm = AutoModel.from_pretrained(
            llm_model_name,
            device_map="auto" if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(llm_model_name)

        if (
            self.tokenizer.pad_token_id is None
            or self.tokenizer.pad_token == ""
            or self.tokenizer.pad_token is None
        ):
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.llm.config.pad_token_id = self.tokenizer.eos_token_id
            else:
                self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                self.llm.resize_token_embeddings(len(self.tokenizer))
                self.llm.config.pad_token_id = self.tokenizer.pad_token_id

        self.soft_prompt_len = soft_prompt_len
        self.max_length = max_length
        hidden_size = self.llm.config.hidden_size

        self.patient_proj = nn.Linear(
            patient_emb_dim,
            hidden_size * soft_prompt_len,
        )

        self.output_layer = nn.Linear(hidden_size, 256)

        predictor_device = get_module_device(self.llm)
        self.patient_proj = self.patient_proj.to(predictor_device)
        self.output_layer = self.output_layer.to(predictor_device)

        if freeze_llm:
            for p in self.llm.parameters():
                p.requires_grad = False

    def get_device(self):
        return get_module_device(self.llm)

    @staticmethod
    def _merge_visit_texts(texts: List[List[str]]) -> List[str]:
        merged = []

        for patient_visits in texts:
            if patient_visits is None or len(patient_visits) == 0:
                merged.append("")
                continue

            valid_visits = []
            for visit_text in patient_visits:
                if visit_text is None:
                    continue
                visit_text = str(visit_text).strip()
                if len(visit_text) == 0:
                    continue
                valid_visits.append(visit_text)

            if len(valid_visits) == 0:
                merged.append("")
                continue

            reversed_visits = list(reversed(valid_visits))

            reversed_visits[0] = f"<last> {reversed_visits[0]}"
            for i in range(1, len(reversed_visits)):
                reversed_visits[i] = f"<not last visit> {reversed_visits[i]}"

            merged.append(" ".join(reversed_visits))

        return merged

    def forward(self, patient_emb, kwargs):
        device = self.get_device()
        patient_emb = patient_emb.to(device)

        texts = kwargs.get("notes_summarized", None)
        if texts is None:
            texts = kwargs.get("notes", None)

        if texts is None:
            raise ValueError("Expected kwargs['notes_summarized'] or kwargs['notes']")

        merged_texts = self._merge_visit_texts(texts)

        enc = self.tokenizer(
            merged_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )

        input_ids = enc["input_ids"].to(device, non_blocking=True)
        tok_mask = enc["attention_mask"].to(device, non_blocking=True)

        B = patient_emb.size(0)
        H = self.llm.config.hidden_size
        S = self.soft_prompt_len

        token_embeds = self.llm.get_input_embeddings()(input_ids)
        token_embeds = token_embeds.to(device=device)

        soft_prompt = self.patient_proj(patient_emb).view(B, S, H)
        soft_prompt = soft_prompt.to(device=device, dtype=token_embeds.dtype)

        inputs_embeds = torch.cat([soft_prompt, token_embeds], dim=1)

        soft_mask = torch.ones((B, S), dtype=torch.bool, device=device)
        full_attn_mask = torch.cat([soft_mask, tok_mask.bool()], dim=1)

        out = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attn_mask,
            output_hidden_states=False,
            return_dict=True,
        )

        hidden = out.last_hidden_state
        full_mask = full_attn_mask.bool()

        denom = full_mask.sum(dim=1, keepdim=True).clamp_min(1)
        pooled = (hidden * full_mask.unsqueeze(-1)).sum(dim=1) / denom
        pooled = pooled.to(dtype=self.output_layer.weight.dtype)

        logits_256 = self.output_layer(pooled)
        return logits_256


class RETAIN(BaseModel):
    def __init__(
        self,
        dataset: SampleEHRDataset,
        feature_keys: List[str],
        label_key: str,
        mode: str,
        pretrained_emb: str = None,
        embedding_dim: int = 256,
        llm_model_name: str = "/gemma",

        # summarizer control
        use_note_summarizer: bool = False,
        summarizer_mode: str = "ppo",   # "ppo" or "none"

        # PPO summarizer config
        summarizer_base_model_name: str = "/gemma",
        summarizer_policy_lora_path: Optional[str] = None,
        summarizer_ref_lora_path: Optional[str] = None,
        summarizer_max_input_length: int = 1024,
        summarizer_max_new_tokens: int = 128,
        summarizer_batch_size: int = 8,
        summarizer_temperature: float = 0.2,
        summarizer_top_p: float = 0.95,
        summarizer_use_bfloat16: bool = True,

        llm_max_length: int = 512,
        **kwargs,
    ):
        super(RETAIN, self).__init__(
            dataset=dataset,
            feature_keys=feature_keys,
            label_key=label_key,
            mode=mode,
            pretrained_emb=pretrained_emb,
        )

        self.embedding_dim = embedding_dim

        if "feature_size" in kwargs:
            raise ValueError("feature_size is determined by embedding_dim")

        self.feat_tokenizers = {}
        self.label_tokenizer = self.get_label_tokenizer()
        self.embeddings = nn.ModuleDict()
        self.linear_layers = nn.ModuleDict()

        for feature_key in self.feature_keys:
            input_info = self.dataset.input_info[feature_key]
            if input_info["type"] not in [str, float, int]:
                raise ValueError("RETAIN only supports str code, float and int as input types")
            elif (input_info["type"] == str) and (input_info["dim"] not in [2, 3]):
                raise ValueError("RETAIN only supports 2-dim or 3-dim str code as input types")
            elif (input_info["type"] in [float, int]) and (input_info["dim"] not in [2, 3]):
                raise ValueError("RETAIN only supports 2-dim or 3-dim float and int as input types")
            self.add_feature_transform_layer(feature_key, input_info)

        output_size = self.get_output_size(self.label_tokenizer)

        self.llm_model = RETAIN_LLM_SoftPrompt(
            llm_model_name=llm_model_name,
            patient_emb_dim=embedding_dim * len(self.feature_keys),
            soft_prompt_len=8,
            freeze_llm=True,
            max_length=llm_max_length,
        )

        self.fc = nn.Linear(256, output_size).to(self.llm_model.get_device())

        self.retain = nn.ModuleDict()
        for feature_key in feature_keys:
            self.retain[feature_key] = RETAINLayer(feature_size=embedding_dim, **kwargs)

        self.use_note_summarizer = use_note_summarizer
        self.summarizer_mode = summarizer_mode

        if self.use_note_summarizer and self.summarizer_mode == "ppo":
            self.note_summarizer = NoteSummarizerPPO(
                base_model_name=summarizer_base_model_name,
                policy_lora_path=summarizer_policy_lora_path,
                ref_lora_path=summarizer_ref_lora_path,
                max_input_length=summarizer_max_input_length,
                max_new_tokens=summarizer_max_new_tokens,
                generation_batch_size=summarizer_batch_size,
                temperature=summarizer_temperature,
                top_p=summarizer_top_p,
                use_bfloat16=summarizer_use_bfloat16,
            )
        else:
            self.note_summarizer = None

    def index_retain(self, **kwargs):
        patient_emb = []

        for feature_key in self.feature_keys:
            input_info = self.dataset.input_info[feature_key]
            dim_, type_ = input_info["dim"], input_info["type"]

            if (dim_ == 2) and (type_ == str):
                x = self.feat_tokenizers[feature_key].batch_encode_2d(kwargs[feature_key])
                x = torch.tensor(x, dtype=torch.long, device=self.device)
                x = self.embeddings[feature_key](x)
                mask = torch.sum(x, dim=2) != 0

            elif (dim_ == 3) and (type_ == str):
                x = self.feat_tokenizers[feature_key].batch_encode_3d(kwargs[feature_key])
                x = torch.tensor(x, dtype=torch.long, device=self.device)
                x = self.embeddings[feature_key](x)
                x = torch.sum(x, dim=2)
                mask = torch.sum(x, dim=2) != 0

            elif (dim_ == 2) and (type_ in [float, int]):
                x, mask = self.padding2d(kwargs[feature_key])
                x = torch.tensor(x, dtype=torch.float, device=self.device)
                x = self.linear_layers[feature_key](x)
                mask = mask.bool().to(self.device)

            elif (dim_ == 3) and (type_ in [float, int]):
                x, mask = self.padding3d(kwargs[feature_key])
                x = torch.tensor(x, dtype=torch.float, device=self.device)
                x = torch.sum(x, dim=2)
                x = self.linear_layers[feature_key](x)
                mask = mask[:, :, 0]
                mask = mask.bool().to(self.device)

            else:
                raise NotImplementedError

            if self.pretrained_emb is not None:
                x = self.linear_layers[feature_key](x)

            x = self.retain[feature_key](x, mask)
            patient_emb.append(x)

        patient_emb = torch.cat(patient_emb, dim=1)
        return patient_emb

    def get_final_history_embedding(self, **kwargs):
        patient_emb = self.index_retain(**kwargs)
        return patient_emb

    def ppo_summary(self, kwargs: Dict) -> Tuple[Dict, Optional[Dict]]:
        """
        Use PPO summarizer to generate summaries.
        No disk cache here because PPO policy changes during training.
        If you cache, your summaries may become stale.
        """
        if self.note_summarizer is None:
            raise ValueError("PPO summarizer is not initialized. Set use_note_summarizer=True and summarizer_mode='ppo'.")

        new_kwargs = copy.deepcopy(kwargs)

        notes = new_kwargs.get("notes", None)
        if notes is None:
            raise ValueError("kwargs['notes'] is required for PPO summarization.")

        ppo_out = self.note_summarizer.generate_batch(notes)
        new_kwargs["notes_summarized"] = ppo_out["summaries"]
        summary_rl_state = ppo_out["rl_state"]

        return new_kwargs, summary_rl_state
    def local_summary(self, kwargs: Dict) -> Tuple[Dict, Optional[Dict]]:
        if self.note_summarizer is None:
            raise ValueError("Local summarizer is not initialized. Set use_note_summarizer=True.")

        new_kwargs = copy.deepcopy(kwargs)

        cache_dir = "../summarization_cache_local"
        os.makedirs(cache_dir, exist_ok=True)

        notes = new_kwargs["notes"]
        patient_ids = new_kwargs["patient_id"]
        visit_ids = new_kwargs["visit_id"]

        summarized_notes = []
        uncached_notes = []
        uncached_positions = []

        for i in range(len(notes)):
            patient_summaries = []

            for j in range(len(notes[i])):
                note = str(notes[i][j]) if notes[i][j] is not None else ""

                pid = str(patient_ids[i]) if not isinstance(patient_ids[i], list) else str(patient_ids[i][j])
                vid = str(visit_ids[i]) if not isinstance(visit_ids[i], list) else str(visit_ids[i][j])

                note_hash = hashlib.md5(note.encode("utf-8")).hexdigest()
                note_id = f"{pid}_{vid}_{note_hash}".replace("/", "_").replace(" ", "_")
                save_path = os.path.join(cache_dir, f"{note_id}.txt")

                if os.path.exists(save_path):
                    with open(save_path, "r", encoding="utf-8") as f:
                        patient_summaries.append(f.read().strip())
                else:
                    patient_summaries.append(None)
                    uncached_notes.append(note)
                    uncached_positions.append((i, j, save_path))

            summarized_notes.append(patient_summaries)

        if len(uncached_notes) > 0:
            generated_summaries = self.note_summarizer.summarize_flat_notes(uncached_notes)

            for k, summary in enumerate(generated_summaries):
                i, j, save_path = uncached_positions[k]
                summarized_notes[i][j] = summary
                with open(save_path, "w", encoding="utf-8") as f:
                    f.write(summary)

        new_kwargs["notes_summarized"] = summarized_notes
        return new_kwargs, None
    def read_saved(self):
        self.saved = True
    def read_llm(self):
        self.saved = False
    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        if self.saved:
            kwargs, summary_rl_state = self.local_summary(kwargs)
        else:
            kwargs, summary_rl_state = self.ppo_summary(kwargs)

        patient_emb = self.get_final_history_embedding(**kwargs)
        patient_emb = patient_emb.to(self.llm_model.get_device())

        logits_256 = self.llm_model(patient_emb, kwargs)
        logits = self.fc(logits_256)

        y_true = self.prepare_labels(
            kwargs[self.label_key],
            self.label_tokenizer,
        ).to(self.llm_model.get_device())

        loss = self.get_loss_function()(logits, y_true)
        y_prob = self.prepare_y_prob(logits).to(self.llm_model.get_device())

        results = {
            "loss": loss,
            "y_prob": y_prob,
            "y_true": y_true,
            "logit": logits,
            "summary_rl_state": summary_rl_state,  # important for PPO update outside
        }

        return results

    def ppo_step(self, summary_rl_state: Dict, reward: float) -> Dict[str, float]:
        """
        Call this from your training loop after computing reward.
        """
        if self.note_summarizer is None:
            raise ValueError("PPO summarizer is not initialized.")
        return self.note_summarizer.ppo_step(summary_rl_state, reward)