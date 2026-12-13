
from pathlib import Path

from pydantic import ValidationError

from app.data.sources.csv_source import CSVSource
from app.data.schemas.campaign import CampaignRecord


class CampaignIngestion:
    """Loads and validates campaign data from a CSV source."""

    def __init__(self, file_path: str | Path):
        self.source = CSVSource(file_path)

    def load_campaigns(self) -> list[CampaignRecord]:
        valid_records = []
        errors = []

        for row_number, row in enumerate(
            self.source.read_records(),
            start=2
        ):
            try:
                campaign = CampaignRecord.model_validate(row)
                valid_records.append(campaign)

            except ValidationError as exc:
                errors.append({
                    "row": row_number,
                    "errors": exc.errors()
                })

        if errors:
            raise ValueError({
                "message": "Some campaign records failed validation",
                "valid_records_count": len(valid_records),
                "invalid_records_count": len(errors),
                "errors": errors[:10],
            })

        return valid_records
