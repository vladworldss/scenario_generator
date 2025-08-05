from logging import Logger

from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
)


class ScenarioGenerator:
    def __init__(self, logger: Logger):
        self._logger = logger

    def generate_scenario(
        self,
        model: GPT2LMHeadModel,
        tokenizer: GPT2Tokenizer,
        prompt: str,
        max_length: int = 200,
    ) -> str:
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        inputs = tokenizer.encode_plus(
            prompt,
            return_tensors="pt",
            add_special_tokens=True,
            return_attention_mask=True,
        )
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        input_ids = input_ids.to(model.device)
        attention_mask = attention_mask.to(model.device)

        self._logger.info(f"Model device: {model.device}, Input device: {input_ids.device}")

        outputs = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            num_return_sequences=1,
            no_repeat_ngram_size=2,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )

        return tokenizer.decode(outputs[0], skip_special_tokens=True)

    @staticmethod
    def save_scenario(scenario: str) -> None:
        with open('generated_scenario.txt', "w", encoding="utf-8") as f:
            f.write(scenario)
