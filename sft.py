import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,2"

import hashlib
import pickle
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from openai import OpenAI
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm
from pyhealth.datasets import split_by_patient, get_dataloader
from transformers import AutoTokenizer
import numpy as np

def check_note_token_lengths_from_loader(train_loader, model_name="/gemma"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    all_lengths = []
    examples = []

    for kwargs in train_loader:
        notes = kwargs["notes"]
        patient_ids = kwargs["patient_id"]
        visit_ids = kwargs["visit_id"]

        for i in range(len(notes)):
            for j in range(len(notes[i])):
                note = "" if notes[i][j] is None else str(notes[i][j]).strip()
                if note == "":
                    continue

                pid = patient_ids[i] if not isinstance(patient_ids[i], list) else patient_ids[i][j]
                vid = visit_ids[i] if not isinstance(visit_ids[i], list) else visit_ids[i][j]

                n_tokens = len(tokenizer(note, add_special_tokens=False)["input_ids"])
                all_lengths.append(n_tokens)
                examples.append((n_tokens, pid, vid, note[:200]))

    all_lengths = sorted(all_lengths)
    examples = sorted(examples, key=lambda x: x[0], reverse=True)

    print("num notes:", len(all_lengths))
    print("min tokens:", min(all_lengths))
    print("max tokens:", max(all_lengths))
    print("mean tokens:", float(np.mean(all_lengths)))
    print("median tokens:", float(np.median(all_lengths)))
    print("\n20th percentile:", float(np.percentile(all_lengths, 10)))
    print("\n20th percentile:", float(np.percentile(all_lengths, 20)))
    print("30th percentile:", float(np.percentile(all_lengths, 30)))
    print("50th percentile:", float(np.percentile(all_lengths, 50)))
    print("50th percentile:", float(np.percentile(all_lengths, 80)))
    print("50th percentile:", float(np.percentile(all_lengths, 90)))
    def check_note_token_lengths_from_loader(train_loader,
                                             model_name="/gemma"):
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        all_lengths = []
        examples = []

        for kwargs in train_loader:
            notes = kwargs["notes"]
            patient_ids = kwargs["patient_id"]
            visit_ids = kwargs["visit_id"]

            for i in range(len(notes)):
                for j in range(len(notes[i])):
                    note = "" if notes[i][j] is None else str(notes[i][j]).strip()
                    if note == "":
                        continue

                    pid = patient_ids[i] if not isinstance(patient_ids[i], list) else patient_ids[i][j]
                    vid = visit_ids[i] if not isinstance(visit_ids[i], list) else visit_ids[i][j]

                    n_tokens = len(tokenizer(note, add_special_tokens=False)["input_ids"])
                    all_lengths.append(n_tokens)
                    examples.append((n_tokens, pid, vid, note[:200]))

        all_lengths = sorted(all_lengths)
        examples = sorted(examples, key=lambda x: x[0], reverse=True)

        print("num notes:", len(all_lengths))
        print("min tokens:", min(all_lengths))
        print("max tokens:", max(all_lengths))
        print("mean tokens:", float(np.mean(all_lengths)))
        print("median tokens:", float(np.median(all_lengths)))

        print("\ntop 10 lengths:")
        print(all_lengths[-10:][::-1])

        print("\ntop 20 lengths:")
        print(all_lengths[-20:][::-1])

        print("\ntop 50 lengths:")
        print(all_lengths[-50:][::-1])

        print("\nTop 10 longest note examples:")
        for x in examples[:10]:
            print("tokens =", x[0], "| patient_id =", x[1], "| visit_id =", x[2])
            print("preview:", x[3])
            print("-" * 80)

        return all_lengths, examples

    return all_lengths, examples
def generate_one_summary(model, tokenizer, note, max_input_length=1024, max_new_tokens=128):
    note = "" if note is None else str(note).strip()

    prompt = (
        "You are a medical researcher. You will receive a noisy discharge note extracted from clinical documentation. "
        "Write a brief, clear summary of the note in no more than 250 tokens. Focus on the most important clinical "
        "information, including diagnoses, medications, major findings, treatments, procedures, and patient-related "
        "information. Ignore irrelevant noise, duplication, and formatting artifacts. Don't use abbreviations in your "
        "summarization and write the full name. Use concise medical language and preserve the key facts accurately:\n\n"
        f"notes: {note}\n\n"
        "summary:"
    )

    enc = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_length,
    )

    first_device = model.get_input_embeddings().weight.device
    input_ids = enc["input_ids"].to(first_device)
    attention_mask = enc["attention_mask"].to(first_device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    new_ids = output_ids[:, input_ids.shape[1]:]
    summary = tokenizer.decode(new_ids[0], skip_special_tokens=True).strip()
    return summary

class FlatNoteDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs  # list of (input_text, target_text)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def train_note_sft_lora(
    train_loader,
    model_name="/gemma",
    openai_model="gpt-5.4-mini",
    output_dir="./note_sft_lora_ckpts",
    epochs=1,
    batch_size=8,
    lr=5e-5,
    max_length=1024,
):
    os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    model = get_peft_model(base_model, lora_config)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    client = OpenAI(api_key="API_KEY")

    cache_dir = "../summarization_cache"
    os.makedirs(cache_dir, exist_ok=True)

    teacher_prompt_template = (
        "You are a medical researcher. You will receive a noisy discharge note extracted from clinical documentation. "
        "Write a brief, clear summary of the note in no more than 250 tokens. Focus on the most important clinical "
        "information, including diagnoses, medications, major findings, treatments, procedures, and patient-related "
        "information. Ignore irrelevant noise, duplication, and formatting artifacts. Don't use abbreviations in your "
        "summarization and write the full name. Use concise medical language and preserve the key facts accurately:\n\n"
        "notes: {note}\n\n"
        "summary:"
    )

    def get_gpt_summary(note, pid, vid):
        note = "" if note is None else str(note)
        pid = str(pid)
        vid = str(vid)

        note_hash = hashlib.md5(note.encode("utf-8")).hexdigest()
        file_id = f"{pid}_{vid}_{note_hash}".replace("/", "_").replace(" ", "_")
        save_path = os.path.join(cache_dir, f"{file_id}.txt")

        if os.path.exists(save_path):
            with open(save_path, "r", encoding="utf-8") as f:
                return f.read().strip()

        prompt = teacher_prompt_template.format(note=note)

        response = client.responses.create(
            model=openai_model,
            input=prompt,
        )
        summary = response.output_text.strip()

        with open(save_path, "w", encoding="utf-8") as f:
            f.write(summary)

        return summary

    # -------------------------------------------------
    # STEP 1: flatten all visits into (input_text, gpt_output)
    # -------------------------------------------------
    flat_pairs = []

    for kwargs in tqdm(train_loader, desc="Building GPT summaries"):
        notes = kwargs["notes"]
        patient_ids = kwargs["patient_id"]
        visit_ids = kwargs["visit_id"]

        for i in range(len(notes)):
            patient_notes = notes[i]

            for j in range(len(patient_notes)):
                note = "" if patient_notes[j] is None else str(patient_notes[j]).strip()
                if note == "":
                    continue

                pid = patient_ids[i] if not isinstance(patient_ids[i], list) else patient_ids[i][j]
                vid = visit_ids[i] if not isinstance(visit_ids[i], list) else visit_ids[i][j]

                gpt_output = get_gpt_summary(note, pid, vid)
                if gpt_output is None:
                    continue

                gpt_output = str(gpt_output).strip()
                if gpt_output == "":
                    continue

                input_text = teacher_prompt_template.format(note=note)

                prompt_ids = tokenizer(
                    input_text,
                    add_special_tokens=False,
                )["input_ids"]

                target_ids = tokenizer(
                    gpt_output,
                    add_special_tokens=False,
                )["input_ids"]

                if len(prompt_ids) >= max_length - 1:
                    continue

                if len(target_ids) == 0:
                    continue

                flat_pairs.append((input_text, gpt_output))

    print("total flattened visit pairs:", len(flat_pairs))
    print("dataset_started")

    # -------------------------------------------------
    # STEP 2: build SFT dataset
    # -------------------------------------------------
    dataset = FlatNoteDataset(flat_pairs)

    def collate_fn(batch):
        input_ids_list = []
        attention_mask_list = []
        labels_list = []

        for input_text, target_text in batch:
            prompt_ids = tokenizer(
                input_text,
                add_special_tokens=False,
            )["input_ids"]

            target_ids = tokenizer(
                target_text,
                add_special_tokens=False,
            )["input_ids"]

            # keep room for eos token
            max_target_len = max_length - len(prompt_ids) - 1

            # remove sample if prompt already too long
            if max_target_len <= 0:
                continue

            target_ids = target_ids[:max_target_len]

            # remove sample if target disappears after truncation
            if len(target_ids) == 0:
                continue

            ids = prompt_ids + target_ids + [tokenizer.eos_token_id]
            labels = [-100] * len(prompt_ids) + target_ids + [tokenizer.eos_token_id]
            attn = [1] * len(ids)

            input_ids_list.append(torch.tensor(ids, dtype=torch.long))
            attention_mask_list.append(torch.tensor(attn, dtype=torch.long))
            labels_list.append(torch.tensor(labels, dtype=torch.long))

        # if all samples in the batch were removed
        if len(input_ids_list) == 0:
            return None

        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids_list,
            batch_first=True,
            padding_value=tokenizer.pad_token_id,
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            attention_mask_list,
            batch_first=True,
            padding_value=0,
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels_list,
            batch_first=True,
            padding_value=-100,
        )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    sft_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )

    # -------------------------------------------------
    # STEP 3: LoRA SFT training
    # -------------------------------------------------
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        steps = 0

        for batch in tqdm(sft_loader, desc=f"SFT optimize epoch {epoch+1}"):
            if batch is None:
                print('error')
                continue
            '''sample_text = tokenizer.decode(
                batch["input_ids"][0][batch["labels"][0] == -100],
                skip_special_tokens=True,
            )

            sample_summary = generate_one_summary(
                model,
                tokenizer,
                sample_text,
                max_input_length=max_length,
                max_new_tokens=128,
            )

            print("generated summary:", sample_summary)
            '''
            first_device = model.get_input_embeddings().weight.device

            input_ids = batch["input_ids"].to(first_device)
            attention_mask = batch["attention_mask"].to(first_device)
            labels = batch["labels"].to(first_device)

            # skip if no valid target tokens
            if (labels != -100).sum().item() == 0:
                continue

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss

            if torch.isnan(loss) or torch.isinf(loss):
                print("skipping bad loss:", loss)
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            #print(loss.item())
            optimizer.step()

            epoch_loss += float(loss.detach().cpu())
            steps += 1

        avg_loss = epoch_loss / max(steps, 1)
        print(f"epoch {epoch + 1} avg_loss = {avg_loss:.6f}")

        save_path = output_dir
        os.makedirs(save_path, exist_ok=True)

        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        print("saved to:", save_path)

    return model, tokenizer, flat_pairs


with open("../EHR_SOFT_PROMPTS/dataset_rad.pkl", "rb") as f:
    mimic3sample = pickle.load(f)

train_ds, val_ds, test_ds = split_by_patient(
    mimic3sample,
    [0.7, 0.0, 0.3],
    seed=42,
)

train_loader = get_dataloader(train_ds, batch_size=12, shuffle=False)

model, tokenizer, flat_pairs = train_note_sft_lora(
    train_loader=train_loader,
    model_name="/gemma",
    openai_model="gpt-5.4-mini",
    output_dir="../lora_check_point_2",
    epochs=10,
    batch_size=1,
    lr=1e-4,
    max_length=6500,
)