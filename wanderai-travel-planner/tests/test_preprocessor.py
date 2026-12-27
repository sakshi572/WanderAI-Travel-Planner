"""Unit tests for Wikivoyage section splitting, boilerplate removal, and deterministic chunk IDs."""

from src.rag.preprocessor import preprocess_wikivoyage_record, split_by_sections

SAMPLE_EXTRACT = """
Jaipur is the capital of Rajasthan, known as the Pink City.

== See ==
Hawa Mahal is a palace built in 1799 with 953 small windows, offering views over the old bazaar streets of Jaipur.
=== Forts ===
Amber Fort sits on a hilltop outside the city center and takes two to three hours to explore thoroughly.

== Eat ==
Dal baati churma and pyaz kachori are popular local dishes found in traditional eateries around Johari Bazaar.

== See also ==
Golden Triangle

== External links ==
https://example.org
"""


def test_split_by_sections_skips_boilerplate_and_keeps_hierarchy():
    sections = split_by_sections(SAMPLE_EXTRACT)
    names = [name for name, _ in sections]
    assert "Overview" in names
    assert "See" in names
    assert "See > Forts" in names
    assert "Eat" in names
    assert "See also" not in names
    assert "External links" not in names


def test_preprocess_produces_deterministic_ids_and_metadata():
    record = {
        "title": "Jaipur",
        "source_url": "https://en.wikivoyage.org/wiki/Jaipur",
        "license": "CC BY-SA 4.0",
        "fetched_at": "2026-12-27T00:00:00+00:00",
        "extract": SAMPLE_EXTRACT,
    }
    first = preprocess_wikivoyage_record(record, chunk_size=300, chunk_overlap=40, min_chunk_chars=30)
    second = preprocess_wikivoyage_record(record, chunk_size=300, chunk_overlap=40, min_chunk_chars=30)

    assert len(first) >= 3
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert all(c.metadata["city_key"] == "jaipur" for c in first)
    assert all(c.metadata["source_license"] == "CC BY-SA 4.0" for c in first)
