import os
from aiohttp import ClientSession, ClientTimeout
from bs4 import BeautifulSoup
import re

from logging import Logger

from settings import SubtitlesParserSettings


class SubtitlesParser:
    def __init__(self, session: ClientSession, config: SubtitlesParserSettings, logger: Logger):
        self._session = session
        self._settings = config
        self._logger = logger

    async def fetch_subtitles(self, url: str) -> str:
        try:
            async with self._session.get(url, timeout=ClientTimeout(10)) as response:
                if response.status == 200:
                    html = await response.text()
                    soup = BeautifulSoup(html, "html.parser")
                    # Placeholder: Extract text (replace with actual parsing logic)
                    subtitle_text = soup.get_text()

                    return subtitle_text
                else:
                    self._logger.error(f"Failed to fetch {url}: Status {response.status}")

                    return ""
        except Exception as e:
            self._logger.error(f"Error fetching {url}: {e}")

            return ""

    def get_cleaned_subtitles(self, input_file: str) -> str:
        with open(os.path.join(self._settings.input_dir, input_file)) as input:
            text = input.read()

            # Remove timestamps (e.g., 00:01:23,456 --> 00:01:25,789)
            text = re.sub(r"\d{2}:\d{2}:\d{2},\d{3}\s*-->\s*\d{2}:\d{2}:\d{2},\d{3}", "", text)
            # Remove line numbers and extra whitespace
            text = re.sub(r"^\d+\s*$", "", text, flags=re.MULTILINE)
            text = re.sub(r"\s+", " ", text).strip()

            return text

    def flush_subtitles(self, subtitles: str, output_file: str) -> None:
        with open(os.path.join(self._settings.output_dir, output_file), "w", encoding="utf-8") as f:
            f.write(subtitles)
