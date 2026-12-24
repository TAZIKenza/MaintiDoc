import logging

from maintidoc.logging_config import (
    configure_logging,
    get_logger,
)


def test_logging_writes_to_file_without_exposing_other_messages(tmp_path):
    configure_logging(log_dir=tmp_path, level="INFO")

    logger = get_logger("test")
    logger.info("Generation completed.")

    log_file = tmp_path / "maintidoc.log"

    for handler in logging.getLogger("maintidoc").handlers:
        handler.flush()

    assert log_file.exists()

    content = log_file.read_text(encoding="utf-8")

    assert "INFO" in content
    assert "maintidoc.test" in content
    assert "Generation completed." in content


def test_logging_does_not_duplicate_handlers(tmp_path):
    configure_logging(log_dir=tmp_path)
    configure_logging(log_dir=tmp_path)

    handlers = [
        handler
        for handler in logging.getLogger("maintidoc").handlers
        if getattr(handler, "_maintidoc_handler", False)
    ]

    assert len(handlers) == 1


def test_invalid_logging_level_is_rejected(tmp_path):
    try:
        configure_logging(log_dir=tmp_path, level="INVALID")
    except ValueError as error:
        assert "invalide" in str(error)
    else:
        raise AssertionError("Un niveau invalide aurait dû être refusé.")
