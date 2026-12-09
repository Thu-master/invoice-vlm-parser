"""Data preprocessing utilities for naver-clova-ix/cord-v2 and VLM chat formatting."""

from __future__ import annotations

import json
from typing import Any, Mapping, Optional, Union

from src.schema import InvoiceSchema, MenuItem, SubTotal, get_prompt_json_schema

SYSTEM_PROMPT: str = (
    "You are an expert Document AI assistant specialized in extracting structured "
    "information from receipts and invoices. Return ONLY a valid JSON object that "
    "strictly conforms to the requested schema. Do not include markdown fences, "
    "explanations, or extra text. Use null for missing fields and numeric values "
    "for all prices."
)


def build_user_prompt(compact_schema: bool = True) -> str:
    """Construct the fixed user instruction prompt containing the target JSON schema.

    Args:
        compact_schema: Whether to embed the compact schema representation.

    Returns:
        Formatted user prompt string.
    """
    schema_str = get_prompt_json_schema(compact=compact_schema)
    return (
        "Extract the receipt/invoice details from the image into the following JSON schema:\n"
        f"{schema_str}"
    )


USER_PROMPT: str = build_user_prompt(compact_schema=True)


def _merge_dict_or_list(raw: Any) -> dict[str, Any]:
    """Merge a dict or a list of dicts (common in CORD-v2) into a single dict."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, list):
        merged: dict[str, Any] = {}
        for item in raw:
            if isinstance(item, dict):
                for key, val in item.items():
                    if key not in merged or merged[key] is None:
                        merged[key] = val
        return merged
    return {}


def _extract_menu_items(raw_menu: Any) -> list[MenuItem]:
    """Convert CORD-v2 `menu` section (dict or list of dicts) into `MenuItem` list."""
    if not raw_menu:
        return []

    raw_items: list[Any] = [raw_menu] if isinstance(raw_menu, dict) else list(raw_menu)
    items: list[MenuItem] = []

    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        raw_name = entry.get("nm") or entry.get("name")
        if raw_name is None:
            continue
        # Handle list-valued names in CORD-v2
        if isinstance(raw_name, list):
            raw_name = " ".join(str(x).strip() for x in raw_name if x is not None and str(x).strip())
        if not str(raw_name).strip():
            continue

        item = MenuItem(
            name=raw_name,
            cnt=entry.get("cnt"),
            price=entry.get("price"),
        )
        items.append(item)

    return items


def parse_cord_ground_truth(raw_gt: Union[str, Mapping[str, Any]]) -> InvoiceSchema:
    """Parse a CORD-v2 `ground_truth` field into a validated `InvoiceSchema`.

    Args:
        raw_gt: Either the raw JSON string from `sample["ground_truth"]` or
            an already-parsed dict containing `gt_parse` (or the `gt_parse`
            dict itself).

    Returns:
        Validated `InvoiceSchema` instance.

    Raises:
        ValueError: If `raw_gt` is not valid JSON or has an unexpected format.
    """
    if isinstance(raw_gt, str):
        try:
            parsed = json.loads(raw_gt)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid CORD-v2 ground_truth JSON: {exc}") from exc
    elif isinstance(raw_gt, Mapping):
        parsed = dict(raw_gt)
    else:
        raise ValueError(f"Unsupported ground_truth type: {type(raw_gt).__name__}")

    gt_parse = parsed.get("gt_parse", parsed)
    if not isinstance(gt_parse, dict):
        raise ValueError("CORD-v2 `gt_parse` field must be a JSON object.")

    menu_items = _extract_menu_items(gt_parse.get("menu"))

    raw_sub = _merge_dict_or_list(gt_parse.get("sub_total"))
    sub_total_obj: Optional[SubTotal] = None
    if raw_sub:
        candidate = SubTotal(
            subtotal_price=raw_sub.get("subtotal_price"),
            tax_price=raw_sub.get("tax_price"),
            service_price=raw_sub.get("service_price"),
        )
        if not candidate.is_empty():
            sub_total_obj = candidate

    raw_total = _merge_dict_or_list(gt_parse.get("total"))
    total_price = raw_total.get("total_price")

    return InvoiceSchema(
        menu=menu_items,
        sub_total=sub_total_obj,
        total_price=total_price,
    )


def format_cord_sample_to_messages(
    sample: Mapping[str, Any],
    *,
    system_prompt: str = SYSTEM_PROMPT,
    user_prompt: str = USER_PROMPT,
    include_assistant: bool = True,
    include_image: bool = True,
) -> dict[str, Any]:
    """Convert a single `naver-clova-ix/cord-v2` sample into VLM chat messages.

    The returned structure follows the standard multimodal chat format used by
    Hugging Face `apply_chat_template`, Qwen2-VL / Qwen2.5-VL, TRL `SFTTrainer`,
    and Unsloth:
        {
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": ...}]},
                {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": ...}]},
                {"role": "assistant", "content": [{"type": "text", "text": clean_json}]},
            ],
            "target_json": clean_json,
        }

    Args:
        sample: A dataset row from `naver-clova-ix/cord-v2` with keys
            `"image"` and `"ground_truth"`.
        system_prompt: Fixed system instruction.
        user_prompt: Fixed user instruction (includes JSON schema).
        include_assistant: Include the assistant turn with clean JSON ground truth.
            Set to False for inference-time formatting.
        include_image: Attach the PIL image object inside the user message content.

    Returns:
        Dictionary containing `"messages"` and `"target_json"` (if `ground_truth` is present).
    """
    user_content: list[dict[str, Any]] = []
    if include_image and "image" in sample and sample["image"] is not None:
        user_content.append({"type": "image", "image": sample["image"]})
    user_content.append({"type": "text", "text": user_prompt})

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": user_content},
    ]

    target_json: Optional[str] = None
    if "ground_truth" in sample and sample["ground_truth"] is not None:
        invoice = parse_cord_ground_truth(sample["ground_truth"])
        target_json = invoice.to_clean_json()
        if include_assistant:
            messages.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": target_json}],
                }
            )

    result: dict[str, Any] = {"messages": messages}
    if target_json is not None:
        result["target_json"] = target_json
    return result


def convert_cord_dataset(
    dataset: Any,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    user_prompt: str = USER_PROMPT,
    include_assistant: bool = True,
    max_samples: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Convert an iterable or Hugging Face Dataset of CORD-v2 samples to chat format.

    Convenient for Google Colab training pipelines (e.g. Unsloth / TRL).

    Args:
        dataset: Hugging Face Dataset split or iterable of CORD-v2 sample dicts.
        system_prompt: Fixed system prompt.
        user_prompt: Fixed user prompt.
        include_assistant: Whether to include the ground-truth assistant turn.
        max_samples: Optional cap on the number of samples to convert.

    Returns:
        List of formatted conversation dicts.
    """
    formatted: list[dict[str, Any]] = []
    for idx, sample in enumerate(dataset):
        if max_samples is not None and idx >= max_samples:
            break
        formatted.append(
            format_cord_sample_to_messages(
                sample,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                include_assistant=include_assistant,
            )
        )
    return formatted
