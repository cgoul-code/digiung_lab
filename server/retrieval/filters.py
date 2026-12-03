"""Metadata filters for retrieval.

SimpleVectorStore does not support nested MetadataFilters, so the whole filter
tree must stay a flat list of MetadataFilter (multi-value → IN).
"""
import logging
from typing import Optional

from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)

# All metadata fields that can be filtered on
FILTERABLE_FIELDS = {
    "tittel",
    "segment",
    "dokumentkategori",
    "antall_deltakere",
    "malgruppe",
    "publisert_av",
    "type_kilde",
}


def build_filters(filter_dict: dict) -> Optional[MetadataFilters]:
    """
    Build a flat LlamaIndex MetadataFilters.

    SimpleVectorStore does not support nested MetadataFilters, so every field
    becomes a single MetadataFilter:
    - Single value per field         → EQ filter
    - Multiple values (';'-joined)   → IN filter (field value is one of these)
    - Multiple fields                → AND across fields
    """
    if not filter_dict:
        return None

    and_conditions = []

    for key, value in filter_dict.items():
        if key not in FILTERABLE_FIELDS:
            logging.warning("Ignoring unknown filter field: %s", key)
            continue
        values = [v.strip() for v in str(value).split(";") if v.strip()]
        if not values:
            continue
        if len(values) == 1:
            and_conditions.append(
                MetadataFilter(key=key, value=values[0], operator=FilterOperator.EQ)
            )
        else:
            # "value is one of these" — a flat IN filter, not a nested OR group.
            and_conditions.append(
                MetadataFilter(key=key, value=values, operator=FilterOperator.IN)
            )

    if not and_conditions:
        return None

    return MetadataFilters(filters=and_conditions, condition=FilterCondition.AND)


def combine_and(*items) -> Optional[MetadataFilters]:
    """AND-combine MetadataFilter / MetadataFilters / None items into a single
    *flat* MetadataFilters. SimpleVectorStore rejects nested MetadataFilters, so
    any AND sub-group is spliced into one flat filter list rather than nested."""
    flat: list[MetadataFilter] = []
    for item in items:
        if item is None:
            continue
        if isinstance(item, MetadataFilters) and item.condition == FilterCondition.AND:
            flat.extend(item.filters)
        else:
            flat.append(item)
    if not flat:
        return None
    return MetadataFilters(filters=flat, condition=FilterCondition.AND)
