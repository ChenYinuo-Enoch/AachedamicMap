"""Default settings for one-paper extraction.

The runner copies these values into its legacy module globals so existing code
can still override settings with assignments such as ``single.MODEL_NAME =``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractionDefaults:
    base_url: str = "https://api.deepseek.com"
    api_key: str = ""
    model_name: str = "deepseek-v4-pro"
    papers_file: str = "4.txt"
    max_papers: int = 1
    output_root: str = "single"
    max_retries: int = 7
    retry_base_delay: float = 2.0
    retry_max_delay: float = 60.0
    retry_jitter: bool = True
    request_timeout: int = 300
    llm_num_ctx: int = 32768
    extraction_max_tokens: int = 16384
    orphan_max_tokens: int = 4096


DEFAULTS = ExtractionDefaults()

