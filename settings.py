import os
import pathlib
from functools import cache
import logging

from pydantic import BaseModel, ConfigDict

from secrets import HF_TOKEN

BASE_DIR = pathlib.Path(__file__).parent


class ImmutableBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    def __hash__(self) -> int:
        return hash(str(self))


class LoggingSettings(ImmutableBaseModel):
    level: int


class SubtitlesParserSettings(ImmutableBaseModel):
    input_dir: str
    output_dir: str


class DatasetConfig(ImmutableBaseModel):
    token: str | None
    model_output_dir: str
    fine_tuned_model_output_dir: str


class Settings(ImmutableBaseModel):
    subtitles: SubtitlesParserSettings
    dataset: DatasetConfig
    logging: LoggingSettings


@cache
def get_settings() -> Settings:
    return Settings(
        subtitles=SubtitlesParserSettings(
            input_dir=os.path.join(BASE_DIR, "subtitles/input/sopranos"),
            output_dir=os.path.join(BASE_DIR, "subtitles/output"),
        ),
        dataset=DatasetConfig(
            token=HF_TOKEN,
            model_output_dir=os.path.join(BASE_DIR, "dataset/model_output"),
            fine_tuned_model_output_dir=os.path.join(BASE_DIR, "dataset/fine_tuned_model"),
        ),
        logging=LoggingSettings(level=logging.INFO),
    )
