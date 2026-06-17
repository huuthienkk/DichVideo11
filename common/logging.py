import logging
import json
import os
import sys
from typing import Any, Dict, Optional

class JsonFormatter(logging.Formatter):
    """
    Custom formatter that outputs log records as JSON lines.
    """
    def format(self, record: logging.LogRecord) -> str:
        log_record = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
            "filename": record.filename,
            "lineno": record.lineno,
        }
        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)
        
        # Merge custom extra fields if present
        if hasattr(record, "extra_fields"):
            extra = getattr(record, "extra_fields")
            if isinstance(extra, dict):
                log_record.update(extra)
                
        return json.dumps(log_record, ensure_ascii=False)


class ConsoleFormatter(logging.Formatter):
    """
    Human-readable log formatter for console output with basic coloring.
    """
    GREY = "\x1b[38;20m"
    YELLOW = "\x1b[33;20m"
    RED = "\x1b[31;20m"
    BOLD_RED = "\x1b[31;1m"
    RESET = "\x1b[0m"
    FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    def __init__(self, use_color: bool = True):
        super().__init__(self.FORMAT)
        self.use_color = use_color and sys.platform != "win32"  # Disable color codes on Windows by default unless requested

    def format(self, record: logging.LogRecord) -> str:
        # Save original levelname
        orig_levelname = record.levelname
        
        if self.use_color:
            if record.levelno == logging.WARNING:
                record.levelname = f"{self.YELLOW}{orig_levelname}{self.RESET}"
            elif record.levelno == logging.ERROR:
                record.levelname = f"{self.RED}{orig_levelname}{self.RESET}"
            elif record.levelno == logging.CRITICAL:
                record.levelname = f"{self.BOLD_RED}{orig_levelname}{self.RESET}"
        
        # If extra fields exist, append them to the message for console readability
        orig_msg = record.msg
        if hasattr(record, "extra_fields"):
            extra = getattr(record, "extra_fields")
            if extra:
                record.msg = f"{orig_msg} | {extra}"

        result = super().format(record)
        
        # Restore record
        record.levelname = orig_levelname
        record.msg = orig_msg
        return result


class StructuredLoggerAdapter(logging.LoggerAdapter):
    """
    Logger adapter that collects additional keyword arguments and inserts them into the extra_fields dictionary.
    """
    def __init__(self, logger: logging.Logger, extra: Dict[str, Any] = None):
        super().__init__(logger, extra or {})

    def log(self, level: int, msg: Any, *args: Any, **kwargs: Any) -> None:
        # Pop extra arguments passed directly in keyword arguments or in 'extra'
        extra_args = kwargs.pop("extra", {})
        # Combine adapter's extra context with local extra args
        combined = {**self.extra, **extra_args}
        
        # Pull other custom kwargs into extra context
        for key in list(kwargs.keys()):
            if key not in ["exc_info", "stack_info", "stacklevel"]:
                combined[key] = kwargs.pop(key)
                
        kwargs["extra"] = {"extra_fields": combined}
        self.logger.log(level, msg, *args, **kwargs)


def setup_logging(log_file_path: Optional[str] = None, level: int = logging.INFO) -> None:
    """
    Configure root logging handlers. Writes human-readable format to stdout, and structured JSON format to file if provided.
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Remove existing handlers to avoid double-logging
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)

    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(ConsoleFormatter(use_color=True))
    root_logger.addHandler(console_handler)

    # File Handler
    if log_file_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_file_path)), exist_ok=True)
        file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
        file_handler.setFormatter(JsonFormatter())
        root_logger.addHandler(file_handler)


def get_logger(name: str) -> StructuredLoggerAdapter:
    """
    Returns a structured logger with context-based logging capabilities.
    """
    return StructuredLoggerAdapter(logging.getLogger(name))
