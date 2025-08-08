import logging
from logging import Logger
from functools import cache
import accelerate
import torch

from settings import LoggingSettings


@cache
def setup_logging(config: LoggingSettings) -> Logger:
    logging.basicConfig(level=config.level, format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger(__name__)

    logger.info(f"Using accelerate version: {accelerate.__version__}")
    logger.info(f"Using torch version: {torch.__version__}")
    logger.info(f"MPS available: {torch.backends.mps.is_available()}")

    return logger
