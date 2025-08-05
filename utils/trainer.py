import os
from accelerate import Accelerator
from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    TextDataset,
    DataCollatorForLanguageModeling,
)
from transformers import Trainer, TrainingArguments

from settings import DatasetConfig, Settings


class SubtitlesTrainer:
    _MODEL_NAME = "gpt2"
    _BLOCK_SIZE = 128
    _EPOCHS = 4
    _BATCH_SIZE = 8
    _SAVE_STEPS = 10_000

    def __init__(self, config: Settings):
        self._settings = config

    def train_model(self, dataset_file: str) -> tuple[GPT2LMHeadModel, GPT2Tokenizer]:
        accelerator = Accelerator()
        tokenizer = GPT2Tokenizer.from_pretrained(self._MODEL_NAME)
        model = GPT2LMHeadModel.from_pretrained(self._MODEL_NAME)
        model = accelerator.prepare(model)

        dataset = TextDataset(
            tokenizer=tokenizer,
            file_path=os.path.join(self._settings.subtitles.output_dir, dataset_file),
            block_size=self._BLOCK_SIZE,
        )
        data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

        training_args = TrainingArguments(
            output_dir=self._settings.dataset.model_output_dir,
            overwrite_output_dir=True,
            num_train_epochs=self._EPOCHS,
            per_device_train_batch_size=self._BATCH_SIZE,
            save_steps=self._SAVE_STEPS,
            save_total_limit=2,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=dataset,
        )
        trainer.train()

        model.save_pretrained(self._settings.dataset.fine_tuned_model_output_dir)
        tokenizer.save_pretrained(self._settings.dataset.fine_tuned_model_output_dir)

        return model, tokenizer
