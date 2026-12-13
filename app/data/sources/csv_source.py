
import csv
from pathlib import Path
from collections.abc import Iterator


class CSVSource:
    """Reads campaign records from a CSV file."""

    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)

        if not self.file_path.exists():
            raise FileNotFoundError(
                f"CSV file not found: {self.file_path}"
            )

        if not self.file_path.is_file():
            raise ValueError(
                f"Expected a file, got: {self.file_path}"
            )

    def read_records(self) -> Iterator[dict]:
        with self.file_path.open(
            mode="r",
            newline="",
            encoding="utf-8-sig"
        ) as file:
            reader = csv.DictReader(file)

            if not reader.fieldnames:
                raise ValueError("CSV file is empty or has no header")

            for row in reader:
                yield row
