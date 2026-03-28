import logging
from pathlib import Path
from datetime import datetime

class SessionLogger:
    def __init__(self, session_id: str, logs_dir: Path):
        self.session_id = session_id
        self.log_file = logs_dir / f"session_{session_id}.log"
        
        # Ensure the logs directory exists
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger(f"session_logger_{session_id}")
        self.logger.setLevel(logging.INFO)
        
        # Prevent adding duplicate handlers if the logger is re-initialized for the same session_id
        if not self.logger.handlers:
            # File handler
            file_handler = logging.FileHandler(self.log_file)
            formatter = logging.Formatter(
                f"[%(asctime)s] [{self.session_id}] [%(levelname)s] [%(stage)s] [%(status)s] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            )
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

    def _log(self, level, stage, status, message, **kwargs):
        self.logger.log(level, message, extra={'stage': stage, 'status': status}, **kwargs)

    def debug(self, stage: str, status: str, detail: str):
        self._log(logging.DEBUG, stage, status, detail)

    def info(self, stage: str, status: str, detail: str):
        self._log(logging.INFO, stage, status, detail)

    def warning(self, stage: str, status: str, detail: str):
        self._log(logging.WARNING, stage, status, detail)

    def error(self, stage: str, status: str, detail: str, exc: Exception = None):
        if exc:
            self._log(logging.ERROR, stage, status, f"{detail} (Error Type: {type(exc).__name__}, Message: {exc})", exc_info=True)
        else:
            self._log(logging.ERROR, stage, status, detail)

    def close(self):
        # Remove all handlers to prevent duplicates or resource leaks
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)

        # Clear existing loggers to ensure fresh logger each time for session_id
        del logging.Logger.manager.loggerDict[f"session_logger_{self.session_id}"]
