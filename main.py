import asyncio
import logging
import re

from accelerate import Accelerator
from bs4 import BeautifulSoup
from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    TextDataset,
    DataCollatorForLanguageModeling,
)
from transformers import Trainer, TrainingArguments

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Example function to fetch subtitles (simplified, replace with real source)
async def fetch_subtitles(session, url):
    """Fetch subtitle text from a URL (placeholder)."""
    try:
        async with session.get(url, timeout=10) as response:
            if response.status == 200:
                html = await response.text()
                soup = BeautifulSoup(html, "html.parser")
                # Placeholder: Extract text (replace with actual parsing logic)
                subtitle_text = soup.get_text()
                return subtitle_text
            else:
                logger.error(f"Failed to fetch {url}: Status {response.status}")
                return ""
    except Exception as e:
        logger.error(f"Error fetching {url}: {e}")
        return ""


def clean_subtitles(text):
    """Clean subtitle text by removing timestamps and metadata."""
    # Remove timestamps (e.g., 00:01:23,456 --> 00:01:25,789)
    text = re.sub(r"\d{2}:\d{2}:\d{2},\d{3}\s*-->\s*\d{2}:\d{2}:\d{2},\d{3}", "", text)
    # Remove line numbers and extra whitespace
    text = re.sub(r"^\d+\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def prepare_dataset(subtitles, output_file="subtitles.txt"):
    """Prepare dataset for fine-tuning."""
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(subtitles)
    return output_file


def train_model(dataset_file, model_name="gpt2"):
    """Fine-tune GPT-2 on subtitle dataset."""
    accelerator = Accelerator()
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model = accelerator.prepare(model)

    # Prepare dataset
    dataset = TextDataset(tokenizer=tokenizer, file_path=dataset_file, block_size=128)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Training arguments
    training_args = TrainingArguments(
        output_dir="./model_output",
        overwrite_output_dir=True,
        num_train_epochs=4,
        per_device_train_batch_size=8,
        save_steps=10_000,
        save_total_limit=2,
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=dataset,
    )

    # Train model
    trainer.train()
    model.save_pretrained("./fine_tuned_model")
    tokenizer.save_pretrained("./fine_tuned_model")
    return model, tokenizer


def generate_scenario(model, tokenizer, prompt, max_length=200):
    """Generate a scenario based on a prompt."""

    # Ensure pad_token_id is set
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Encode prompt with attention mask
    inputs = tokenizer.encode_plus(
        prompt, return_tensors="pt", add_special_tokens=True, return_attention_mask=True
    )
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    # Move inputs to the same device as the model
    input_ids = input_ids.to(model.device)
    attention_mask = attention_mask.to(model.device)

    logger.info(f"Model device: {model.device}, Input device: {input_ids.device}")

    # Generate scenario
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


async def main():
    """Main function to fetch subtitles, train model, and generate scenario."""
    # Example subtitle fetching (replace with real data source)
    # subtitle_url = "https://example.com/subtitles"  # Replace with actual URL
    # async with aiohttp.ClientSession() as session:
    #     subtitle_text = await fetch_subtitles(session, subtitle_url)

    with open("subtitles/sopranos/The Sopranos - 1x06 - Pax Soprana.en.srt") as input:
        subtitle_text = input.read()

    # Clean and prepare dataset
    cleaned_text = clean_subtitles(
        subtitle_text
        or "INT. COFFEE SHOP - DAY\nALICE: Hey, how's it going?\nBOB: Not bad, just chilling."
    )
    dataset_file = prepare_dataset(cleaned_text)

    # Train model
    model, tokenizer = train_model(dataset_file)

    # Generate scenario
    prompt = "INT. COFFEE SHOP - DAY\nTwo friends discuss a mysterious letter."
    scenario = generate_scenario(model, tokenizer, prompt)
    logger.info(f"Generated Scenario:\n{scenario}")

    # Save output
    with open("generated_scenario.txt", "w", encoding="utf-8") as f:
        f.write(scenario)


if __name__ == "__main__":
    asyncio.run(main())
