"""Evaluation script for invoice VLM extraction: JSON Validity, Total EM, and Field F1."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from src.data_utils import parse_cord_ground_truth
from src.postprocess import postprocess_prediction
from src.schema import InvoiceSchema

InvoiceLike = Union[str, Mapping[str, Any], InvoiceSchema]


@dataclass
class FieldMetrics:
    """Precision, recall, F1, and support counts for a single field or overall."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

    @property
    def support(self) -> int:
        return self.tp + self.fn


@dataclass
class EvaluationReport:
    """Aggregated evaluation metrics across a dataset of predictions and ground truths."""

    num_samples: int
    valid_json_count: int
    total_price_exact_matches: int
    needs_human_review_count: int
    overall_field_metrics: FieldMetrics
    per_field_metrics: dict[str, FieldMetrics] = field(default_factory=dict)

    @property
    def json_validity_rate(self) -> float:
        return (self.valid_json_count / self.num_samples * 100.0) if self.num_samples else 0.0

    @property
    def total_price_exact_match(self) -> float:
        return (
            (self.total_price_exact_matches / self.num_samples * 100.0)
            if self.num_samples
            else 0.0
        )

    @property
    def field_f1(self) -> float:
        return self.overall_field_metrics.f1 * 100.0

    @property
    def human_review_rate(self) -> float:
        return (
            (self.needs_human_review_count / self.num_samples * 100.0)
            if self.num_samples
            else 0.0
        )


def _normalize_text(value: Optional[str]) -> Optional[str]:
    """Lowercase and collapse whitespace for fair string comparison."""
    if value is None:
        return None
    normalized = re.sub(r"\s+", " ", value.strip().lower())
    return normalized if normalized else None


def _normalize_number(value: Optional[float]) -> Optional[str]:
    """Normalize numeric prices to a canonical string rounded to 2 decimal places."""
    if value is None:
        return None
    return f"{round(float(value), 2):.2f}"


def _flatten_invoice_fields(invoice: Optional[InvoiceSchema]) -> Counter[tuple[str, str]]:
    """Flatten an `InvoiceSchema` into a multiset of `(field_name, normalized_value)` pairs."""
    counts: Counter[tuple[str, str]] = Counter()
    if invoice is None:
        return counts

    if invoice.total_price is not None:
        val = _normalize_number(invoice.total_price)
        if val is not None:
            counts[("total_price", val)] += 1

    if invoice.sub_total is not None:
        for attr in ("subtotal_price", "tax_price", "service_price"):
            num = getattr(invoice.sub_total, attr)
            if num is not None:
                val = _normalize_number(num)
                if val is not None:
                    counts[(f"sub_total.{attr}", val)] += 1

    for item in invoice.menu:
        name = _normalize_text(item.name)
        if name is not None:
            counts[("menu.name", name)] += 1
        cnt = _normalize_text(item.cnt)
        if cnt is not None:
            counts[("menu.cnt", cnt)] += 1
        if item.price is not None:
            val = _normalize_number(item.price)
            if val is not None:
                counts[("menu.price", val)] += 1

    return counts


def _parse_ground_truth(gt: InvoiceLike) -> InvoiceSchema:
    """Normalize a ground-truth item (CORD-v2 string, JSON string, dict, or InvoiceSchema)."""
    if isinstance(gt, InvoiceSchema):
        return gt
    if isinstance(gt, str):
        parsed = json.loads(gt)
        if isinstance(parsed, dict) and "gt_parse" in parsed:
            return parse_cord_ground_truth(parsed)
        return InvoiceSchema.model_validate(parsed)
    if isinstance(gt, Mapping):
        if "gt_parse" in gt:
            return parse_cord_ground_truth(gt)
        return InvoiceSchema.model_validate(dict(gt))
    raise TypeError(f"Unsupported ground truth type: {type(gt).__name__}")


def _parse_prediction(pred: InvoiceLike) -> tuple[bool, Optional[InvoiceSchema], bool]:
    """Normalize a prediction and return `(is_valid_json, invoice, needs_human_review)`."""
    if isinstance(pred, InvoiceSchema):
        res = postprocess_prediction(pred.to_clean_json())
        return (res.is_valid_json, res.invoice, res.needs_human_review)
    if isinstance(pred, Mapping):
        res = postprocess_prediction(json.dumps(dict(pred), ensure_ascii=False))
        return (res.is_valid_json, res.invoice, res.needs_human_review)
    if isinstance(pred, str):
        res = postprocess_prediction(pred)
        return (res.is_valid_json, res.invoice, res.needs_human_review)
    return (False, None, True)


def _totals_match(
    pred_total: Optional[float],
    gt_total: Optional[float],
    tolerance: float = 1e-2,
) -> bool:
    """Return True if predicted and ground-truth `total_price` match within tolerance."""
    if pred_total is None and gt_total is None:
        return True
    if pred_total is None or gt_total is None:
        return False
    return abs(pred_total - gt_total) <= tolerance


def evaluate_predictions(
    predictions: Sequence[InvoiceLike],
    ground_truths: Sequence[InvoiceLike],
    *,
    price_tolerance: float = 1e-2,
) -> EvaluationReport:
    """Compute JSON Validity Rate, `total_price` Exact Match, and Field-level F1.

    Args:
        predictions: Sequence of model predictions (raw strings, dicts, or `InvoiceSchema`).
        ground_truths: Sequence of ground-truth invoices (CORD-v2 strings, JSON strings,
            dicts, or `InvoiceSchema`).
        price_tolerance: Tolerance for exact match on `total_price`.

    Returns:
        `EvaluationReport` containing overall and per-field metrics.

    Raises:
        ValueError: If `predictions` and `ground_truths` have different lengths.
    """
    if len(predictions) != len(ground_truths):
        raise ValueError(
            f"Length mismatch: got {len(predictions)} predictions "
            f"and {len(ground_truths)} ground truths."
        )

    valid_count = 0
    total_em_count = 0
    review_count = 0
    overall = FieldMetrics()
    per_field: dict[str, FieldMetrics] = {}

    for pred_raw, gt_raw in zip(predictions, ground_truths):
        gt_invoice = _parse_ground_truth(gt_raw)
        is_valid, pred_invoice, needs_review = _parse_prediction(pred_raw)

        if is_valid:
            valid_count += 1
        if needs_review:
            review_count += 1

        if is_valid and pred_invoice is not None:
            if _totals_match(pred_invoice.total_price, gt_invoice.total_price, price_tolerance):
                total_em_count += 1

        pred_fields = _flatten_invoice_fields(pred_invoice if is_valid else None)
        gt_fields = _flatten_invoice_fields(gt_invoice)

        intersection = pred_fields & gt_fields
        tp = sum(intersection.values())
        fp = sum((pred_fields - gt_fields).values())
        fn = sum((gt_fields - pred_fields).values())

        overall.tp += tp
        overall.fp += fp
        overall.fn += fn

        # Update per-field breakdown
        all_field_names = {k[0] for k in pred_fields} | {k[0] for k in gt_fields}
        for fname in all_field_names:
            fm = per_field.setdefault(fname, FieldMetrics())
            p_sub = Counter({k: v for k, v in pred_fields.items() if k[0] == fname})
            g_sub = Counter({k: v for k, v in gt_fields.items() if k[0] == fname})
            fm.tp += sum((p_sub & g_sub).values())
            fm.fp += sum((p_sub - g_sub).values())
            fm.fn += sum((g_sub - p_sub).values())

    return EvaluationReport(
        num_samples=len(ground_truths),
        valid_json_count=valid_count,
        total_price_exact_matches=total_em_count,
        needs_human_review_count=review_count,
        overall_field_metrics=overall,
        per_field_metrics=per_field,
    )


def format_markdown_report(report: EvaluationReport) -> str:
    """Format an `EvaluationReport` as a clean Markdown summary and per-field table."""
    lines: list[str] = [
        "### Invoice Extraction Evaluation Results",
        "",
        "| Metric | Score | Details |",
        "| :--- | :---: | :--- |",
        (
            f"| **JSON Validity Rate** | **{report.json_validity_rate:.2f}%** | "
            f"{report.valid_json_count} / {report.num_samples} valid |"
        ),
        (
            f"| **Total Price Exact Match** | **{report.total_price_exact_match:.2f}%** | "
            f"{report.total_price_exact_matches} / {report.num_samples} matched |"
        ),
        (
            f"| **Field-level F1 (Micro)** | **{report.field_f1:.2f}%** | "
            f"P={report.overall_field_metrics.precision * 100:.2f}%, "
            f"R={report.overall_field_metrics.recall * 100:.2f}% |"
        ),
        (
            f"| **Flagged for Human Review** | {report.human_review_rate:.2f}% | "
            f"{report.needs_human_review_count} / {report.num_samples} flagged |"
        ),
    ]

    if report.per_field_metrics:
        lines.extend(
            [
                "",
                "#### Per-Field Breakdown",
                "",
                "| Field | Precision | Recall | F1 | Support |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        field_order = [
            "menu.name",
            "menu.cnt",
            "menu.price",
            "sub_total.subtotal_price",
            "sub_total.tax_price",
            "sub_total.service_price",
            "total_price",
        ]
        ordered_names = [f for f in field_order if f in report.per_field_metrics]
        ordered_names.extend(
            sorted(f for f in report.per_field_metrics if f not in field_order)
        )
        for fname in ordered_names:
            fm = report.per_field_metrics[fname]
            lines.append(
                f"| `{fname}` | {fm.precision * 100:.2f}% | "
                f"{fm.recall * 100:.2f}% | **{fm.f1 * 100:.2f}%** | {fm.support} |"
            )

    return "\n".join(lines)


def _load_records(path: Path) -> list[Any]:
    """Load a list of predictions or ground truths from a `.json` or `.jsonl` file."""
    text = path.read_text(encoding="utf-8").strip()
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}, got {type(data).__name__}.")
    return data


def main() -> None:
    """CLI entry point for evaluating saved prediction and ground-truth files."""
    parser = argparse.ArgumentParser(
        description="Evaluate VLM invoice extraction predictions against ground truths."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Path to predictions file (.json list or .jsonl).",
    )
    parser.add_argument(
        "--ground-truths",
        type=Path,
        required=True,
        help="Path to ground truths file (.json list or .jsonl).",
    )
    parser.add_argument(
        "--price-tolerance",
        type=float,
        default=1e-2,
        help="Numeric tolerance for total_price Exact Match (default: 0.01).",
    )
    args = parser.parse_args()

    preds = _load_records(args.predictions)
    gts = _load_records(args.ground_truths)

    report = evaluate_predictions(preds, gts, price_tolerance=args.price_tolerance)
    print(format_markdown_report(report))


if __name__ == "__main__":
    main()
