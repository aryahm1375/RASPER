from pyhealth.datasets import split_by_patient, get_dataloader
import pickle
from pyhealth.datasets import get_dataloader
from trainer import Trainer
from model import RETAIN
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,2"

for seed in [42, 24, 12]:
    for task in ['readmission']:
        if task == 'readmission':
            with open("../EHR_SOFT_PROMPTS/dataset_rad.pkl", "rb") as f: # Use Pyhealth here
                mimic3sample = pickle.load(f)
        else:
            with open("../EHR_SOFT_PROMPTS/dataset.pkl", "rb") as f:
                mimic3sample = pickle.load(f)
        train_ds, val_ds, test_ds = split_by_patient(mimic3sample, [0.7, 0.0, 0.3], seed=42)
        train_loader = get_dataloader(train_ds, batch_size=12, shuffle=False)
        val_loader = get_dataloader(val_ds, batch_size=12, shuffle=False)
        test_loader = get_dataloader(test_ds, batch_size=12, shuffle=False)

        model = RETAIN(
                feature_keys=['conditions', 'procedures','drugs_hist'],
                label_key="label",
                embedding_dim=256,
                dataset=mimic3sample,
                mode='binary',
                use_note_summarizer=True,
            )
        trainer = Trainer(model=model)
        trainer.train(
            train_dataloader=train_loader,
            val_dataloader=test_loader,
            epochs=30,
            monitor="pr_auc",
            optimizer_params={"lr": 1e-4},  # Using learning rate of 5e-5
            load_best_model_at_last = False,
            the_text=f'{seed}_{task}_MIMICIII'

    )