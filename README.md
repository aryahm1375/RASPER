# RASPER: Reinforcement Learning from Predictor Feedback for Clinical Note Summarization and EHR Prediction

This repository contains the implementation of **RASPER**, a framework for integrating structured Electronic Health Records (EHRs) with clinical note summaries for downstream healthcare prediction tasks.

RASPER combines three main components:

1. A **structured EHR encoder** based on RETAIN, which models longitudinal medical codes such as diagnoses, procedures, and medication history.
2. A **tunable LLM summarizer**, which converts noisy discharge notes into concise visit-level clinical summaries.
3. An **LLM-aware predictor**, which integrates structured EHR soft prompts with summarized clinical notes for patient-level outcome prediction.

The summarizer is first initialized with supervised fine-tuning (SFT) and then optimized using **Reinforcement Learning from Predictor Feedback (RLPF)**. Instead of relying on a separate LLM judge, RASPER uses the downstream predictor loss as the feedback signal, encouraging summaries that are useful for the target prediction task.

---

## Repository Structure

```text
.
├── main.py          # Main training script
├── model.py         # RETAIN encoder, soft-prompt LLM predictor, and full RASPER model
├── summarizer.py    # PPO-based clinical note summarizer
├── sft.py           # Supervised fine-tuning script for the summarizer
├── trainer.py       # Training, evaluation, metrics, and predictor-feedback reward loop
└── README.md