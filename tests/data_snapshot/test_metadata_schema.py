"""Test the canonical Data Snapshot Metadata Schema."""

import json
from pathlib import Path

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

import ai4data.data_snapshot.metadata_schema as metadata_models
from ai4data.data_snapshot import DataSnapshotMetadata

_STATIC = Path(__file__).resolve().parents[2] / "website" / "static"


def test_minimal_record_is_empty_and_forbids_unknown_fields() -> None:
    """Accept an empty record while rejecting fields outside the schema."""
    assert DataSnapshotMetadata().model_dump(exclude_none=True) == {}
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        DataSnapshotMetadata.model_validate({"source_document_title": "Removed"})


def test_every_public_field_example_validates() -> None:
    """Validate every published example against its canonical field type."""
    for name in metadata_models.__all__:
        model = getattr(metadata_models, name)
        if not isinstance(model, type) or not issubclass(model, BaseModel):
            continue
        for field_name, field in model.model_fields.items():
            assert field.examples, f"{name}.{field_name} has no examples"
            adapter = TypeAdapter(field.rebuild_annotation())
            for example in field.examples:
                adapter.validate_python(example)
                if model is DataSnapshotMetadata:
                    model.model_validate({field_name: example})


def test_published_schema_matches_model() -> None:
    """Keep the downloadable JSON Schema in sync with the production model."""
    path = _STATIC / "schemas" / "data_snapshot_metadata_schema_v1.5.schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))

    assert schema == DataSnapshotMetadata.model_json_schema(mode="validation")
    assert schema["title"] == "Data Snapshot Metadata Schema v1.5"
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["x-schema-version"] == "1.5"


def test_validate_existing_v1_4_record() -> None:
    """Read the existing gold example with the v1.5 model."""
    path = (
        _STATIC
        / "img"
        / "snapshot"
        / "policy_brief_on_shona_community_from_stateless_to_citizens_figure_000.json"
    )
    record = DataSnapshotMetadata.model_validate_json(path.read_text(encoding="utf-8"))
    assert record.idno is None
    assert record.curator_notes is None


@pytest.mark.parametrize(
    "record",
    [{"idno": "  "}, {"curator_notes": []}, {"curator_notes": [" "]}],
)
def test_curation_fields_reject_empty_values(record: dict) -> None:
    """Require non-empty text for identifiers and individual notes."""
    with pytest.raises(ValidationError):
        DataSnapshotMetadata.model_validate(record)
