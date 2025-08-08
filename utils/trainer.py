import os
from logging import Logger

from accelerate import Accelerator
from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    TextDataset,
    DataCollatorForLanguageModeling,
    AutoTokenizer,
    AutoModelForCausalLM,
)
from transformers import Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model
import torch

from huggingface_hub import login
from settings import Settings


class SubtitlesTrainer:
    _MODEL_NAME = "gpt2"
    _BLOCK_SIZE = 64
    _EPOCHS = 1
    _BATCH_SIZE = 4
    _SAVE_STEPS = 10_000

    def __init__(self, config: Settings, logger: Logger):
        self._settings = config
        self._logger = logger

    def login(self):
        if self._settings.dataset.token:
            login(token=self._settings.dataset.token)
            self._logger.info("Logged into Hugging Face with token")
        else:
            self._logger.warning(
                "HF_TOKEN not set. Please set the environment variable or log in manually with huggingface-cli."
            )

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

    def train_model_2(self, dataset_file, model_name="mistralai/Mistral-7B-v0.1"):
        """Fine-tune Mistral-7B with LoRA on subtitle dataset or load existing model."""
        try:
            accelerator = Accelerator(mixed_precision="no")
            device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            self._logger.info(f"Using device: {device}")
            tokenizer = AutoTokenizer.from_pretrained(model_name, token=self._settings.dataset.token)

            self._logger.info(f"Fine-tuning {model_name} with LoRA")
            model = AutoModelForCausalLM.from_pretrained(
                model_name, token=self._settings.dataset.token, torch_dtype=torch.float16
            )

            # Apply LoRA
            lora_config = LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_config)

            # Move model to MPS or CPU, handling meta tensors
            if any(param.is_meta for param in model.parameters()):
                self._logger.info("Moving model from meta to device")
                model.to_empty(device=device)
            else:
                model.to(device)

            model = accelerator.prepare(model)

            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id

            dataset = TextDataset(
                tokenizer=tokenizer,
                file_path=os.path.join(self._settings.subtitles.output_dir, dataset_file),
                block_size=128,
            )
            data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
            # TODO: для каждого типа модели - своя поддиректория
            training_args = TrainingArguments(
                output_dir=self._settings.dataset.model_output_dir,
                overwrite_output_dir=True,
                num_train_epochs=self._EPOCHS,
                per_device_train_batch_size=1,  # Reduced for MPS
                gradient_accumulation_steps=8,  # Effective batch size = 4
                save_steps=self._SAVE_STEPS,
                save_total_limit=2,
                fp16=False,  # Mixed precision for memory efficiency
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
            self._logger.info(f"Saved fine-tuned model to {self._settings.dataset.fine_tuned_model_output_dir}")

            return model, tokenizer
        except Exception as e:
            self._logger.error(f"Error during model training/loading: {e}")
            raise
