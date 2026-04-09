import logging
from pathlib import Path


def setup_file_logger(log_dir: Path, filename: str = "train.log") -> None:
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / filename
    print(f"[Logger] 日志文件: {log_file.resolve()}")
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(asctime)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        filename=str(log_file),
        filemode="w",
    )
    logging.info("Logging initialized — file: %s", log_file)
