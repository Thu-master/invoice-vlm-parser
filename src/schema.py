"""Pydantic v2 schema definitions for invoice/receipt extraction (CORD-v2)."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


def parse_price(value: Any) -> Optional[float]:
    """Parse messy receipt currency strings into a float.

    Handles common receipt formats including Indonesian Rupiah (CORD-v2)
    where '.' or ',' may act as thousands separators (e.g. '75,000', '75.000',
    '1.250.000') as well as standard decimal prices (e.g. '12.50', '1,234.56',
    '1.234,56', '-5,000', '(5,000)').

    Args:
        value: Raw price value (int, float, str, list, or None).

    Returns:
        Parsed float value, or None if the input cannot be parsed as a number.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        value = " ".join(str(v) for v in value if v is not None)

    text = str(value).strip()
    if not text:
        return None

    # Handle accounting-style negative parentheses e.g. "(5,000)"
    is_negative = False
    if text.startswith("(") and text.endswith(")"):
        is_negative = True
        text = text[1:-1].strip()
    elif text.startswith("-"):
        is_negative = True
        text = text[1:].strip()

    # Keep only digits, dots, and commas
    cleaned = re.sub(r"[^\d.,]", "", text)
    if not cleaned or not any(ch.isdigit() for ch in cleaned):
        return None

    # Determine whether '.' and ',' are thousands or decimal separators
    if "." in cleaned and "," in cleaned:
        # Whichever separator appears last is the decimal separator if followed by 1-2 digits
        last_dot = cleaned.rfind(".")
        last_comma = cleaned.rfind(",")
        if last_dot > last_comma:
            # e.g. 1,234.56
            normalized = cleaned.replace(",", "")
        else:
            # e.g. 1.234,56
            normalized = cleaned.replace(".", "").replace(",", ".")
    elif "," in cleaned:
        parts = cleaned.split(",")
        if len(parts) == 2 and len(parts[1]) in (1, 2):
            # Likely decimal comma e.g. 12,50
            normalized = cleaned.replace(",", ".")
        else:
            # Likely thousands separator e.g. 75,000 or 1,250,000
            normalized = cleaned.replace(",", "")
    elif "." in cleaned:
        parts = cleaned.split(".")
        if len(parts) == 2 and len(parts[1]) in (1, 2):
            # Likely decimal dot e.g. 12.50
            normalized = cleaned
        elif all(len(p) == 3 for p in parts[1:]):
            # Likely thousands separator e.g. 75.000 or 1.250.000
            normalized = cleaned.replace(".", "")
        else:
            normalized = cleaned
    else:
        normalized = cleaned

    try:
        result = float(normalized)
        return -result if is_negative else result
    except ValueError:
        return None


def _clean_optional_str(value: Any) -> Optional[str]:
    """Normalize string or list-of-strings fields to a stripped string or None."""
    if value is None:
        return None
    if isinstance(value, list):
        joined = " ".join(str(v).strip() for v in value if v is not None and str(v).strip())
        return joined if joined else None
    text = str(value).strip()
    return text if text else None


class MenuItem(BaseModel):
    """A single line item on an invoice or receipt."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    name: str = Field(..., description="Name of the purchased item or dish.")
    cnt: Optional[str] = Field(
        default=None,
        description="Quantity of the item (e.g., '1', '2', '2x').",
    )
    price: Optional[float] = Field(
        default=None,
        description="Line-item total price as a numeric value.",
    )

    @field_validator("name", mode="before")
    @classmethod
    def validate_name(cls, v: Any) -> str:
        cleaned = _clean_optional_str(v)
        if not cleaned:
            raise ValueError("Menu item 'name' must be a non-empty string.")
        return cleaned

    @field_validator("cnt", mode="before")
    @classmethod
    def validate_cnt(cls, v: Any) -> Optional[str]:
        return _clean_optional_str(v)

    @field_validator("price", mode="before")
    @classmethod
    def validate_price(cls, v: Any) -> Optional[float]:
        return parse_price(v)


class SubTotal(BaseModel):
    """Subtotal, tax, and service charge breakdown of an invoice/receipt."""

    model_config = ConfigDict(extra="ignore")

    subtotal_price: Optional[float] = Field(
        default=None,
        description="Total price before tax and service charges.",
    )
    tax_price: Optional[float] = Field(
        default=None,
        description="Tax amount (e.g., VAT, PB1, GST), if present.",
    )
    service_price: Optional[float] = Field(
        default=None,
        description="Service charge amount, if present.",
    )

    @field_validator("subtotal_price", "tax_price", "service_price", mode="before")
    @classmethod
    def validate_numeric_fields(cls, v: Any) -> Optional[float]:
        return parse_price(v)

    def is_empty(self) -> bool:
        """Return True if all subtotal fields are None."""
        return (
            self.subtotal_price is None
            and self.tax_price is None
            and self.service_price is None
        )


class InvoiceSchema(BaseModel):
    """Standardized invoice/receipt schema aligned with CORD-v2."""

    model_config = ConfigDict(extra="ignore")

    menu: list[MenuItem] = Field(
        default_factory=list,
        description="List of purchased items with name, quantity (cnt), and price.",
    )
    sub_total: Optional[SubTotal] = Field(
        default=None,
        description="Subtotal breakdown (subtotal_price, tax_price, service_price).",
    )
    total_price: Optional[float] = Field(
        default=None,
        description="Final grand total amount on the receipt/invoice.",
    )

    @field_validator("total_price", mode="before")
    @classmethod
    def validate_total_price(cls, v: Any) -> Optional[float]:
        return parse_price(v)

    def to_clean_json(self, indent: Optional[int] = None) -> str:
        """Serialize the invoice to a clean JSON string."""
        return self.model_dump_json(indent=indent)


def get_prompt_json_schema(compact: bool = True) -> str:
    """Export a clean, token-efficient JSON schema string for VLM prompts.

    Args:
        compact: If True, returns a concise template-like JSON schema string
            optimized for VLM instruction prompts. If False, returns the full
            Pydantic-generated JSON Schema (without verbose titles).

    Returns:
        JSON schema string ready to embed in system/user prompts.
    """
    if compact:
        compact_schema = {
            "menu": [
                {
                    "name": "string",
                    "cnt": "string | null",
                    "price": "number | null",
                }
            ],
            "sub_total": {
                "subtotal_price": "number | null",
                "tax_price": "number | null",
                "service_price": "number | null",
            },
            "total_price": "number | null",
        }
        return json.dumps(compact_schema, ensure_ascii=False, separators=(",", ":"))

    raw_schema = InvoiceSchema.model_json_schema()

    def _strip_titles(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                k: _strip_titles(v)
                for k, v in obj.items()
                if k != "title"
            }
        if isinstance(obj, list):
            return [_strip_titles(item) for item in obj]
        return obj

    cleaned_schema = _strip_titles(raw_schema)
    return json.dumps(cleaned_schema, ensure_ascii=False, separators=(",", ":"))
