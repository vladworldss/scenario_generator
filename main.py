import asyncio

import aiohttp

from settings import get_settings
from utils.logging import setup_logging
from utils.scenario_generator import ScenarioGenerator
from utils.subtitles import SubtitlesParser
from utils.trainer import SubtitlesTrainer


async def main() -> None:
    config = get_settings()

    logger = setup_logging(config.logging)
    trainer = SubtitlesTrainer(config, logger)
    trainer.login()

    async with aiohttp.ClientSession() as session:
        parser = SubtitlesParser(session=session, config=config.subtitles, logger=logger)

        cleaned_subtitles = parser.get_cleaned_subtitles("The Sopranos - 1x06 - Pax Soprana.en.srt")
        parser.flush_subtitles(cleaned_subtitles, "subtitles.txt")
        model, tokenizer = trainer.train_model_2("subtitles.txt")

        scenario_generator = ScenarioGenerator(logger)
        prompt = "INT. COFFEE SHOP - DAY\nTwo friends discuss a mysterious letter."
        scenario = scenario_generator.generate_scenario(model, tokenizer, prompt)

        logger.info(f"Generated Scenario:\n{scenario}")
        scenario_generator.save_scenario(scenario)


if __name__ == "__main__":
    asyncio.run(main())
