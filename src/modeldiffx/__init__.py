"""modeldiffx — behavioral regression testing for LLMs."""

__version__ = "0.4.0"

from modeldiffx._types import (
    ChangeType,
    DiffEntry,
    DiffReport,
    FingerprintResult,
    ModeldiffError,
    Prompt,
    Response,
    Severity,
    Snapshot,
)
from modeldiffx.capture import capture
from modeldiffx.diff import diff_snapshots
from modeldiffx.generator import (
    CaseResult,
    SuiteResult,
    TestCase,
    TestSuite,
    extract_key_phrases,
    generate_suite_from_snapshot,
    run_suite,
)
from modeldiffx.html_report import format_html, save_html
from modeldiffx.parquet import (
    Column,
    ParquetTable,
    format_table,
    merge_tables,
    snapshot_to_table,
)
from modeldiffx.plugin import SnapshotHelper
from modeldiffx.merging import (
    CKAResult,
    SLERPResult,
    TIESResult,
    compute_cka,
    slerp,
    ties_merge,
)
from modeldiffx.similarity import (
    OutputSimilarity,
    SimilarityMetric,
    SimilarityResult,
    cosine_similarity,
    format_similarity_report,
    jaccard_similarity,
    levenshtein_distance,
)

__all__ = [
    "ChangeType",
    "DiffEntry",
    "DiffReport",
    "FingerprintResult",
    "ModeldiffError",
    "Prompt",
    "Response",
    "Severity",
    "Snapshot",
    "SnapshotHelper",
    "capture",
    "CaseResult",
    "SuiteResult",
    "TestCase",
    "TestSuite",
    "extract_key_phrases",
    "generate_suite_from_snapshot",
    "run_suite",
    "diff_snapshots",
    "format_html",
    "save_html",
    "OutputSimilarity",
    "SimilarityMetric",
    "SimilarityResult",
    "cosine_similarity",
    "format_similarity_report",
    "jaccard_similarity",
    "levenshtein_distance",
    "Column",
    "ParquetTable",
    "format_table",
    "merge_tables",
    "snapshot_to_table",
    "CKAResult",
    "SLERPResult",
    "TIESResult",
    "compute_cka",
    "slerp",
    "ties_merge",
]
