"""Gradio web demo for Invoice VLM Parser (deployable to Hugging Face Spaces)."""

from __future__ import annotations

import html
import logging
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import gradio as gr
import numpy as np
import torch
from PIL import Image

# Ensure repository root is importable (works both locally and on HF Spaces)
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_utils import SYSTEM_PROMPT, USER_PROMPT, format_cord_sample_to_messages
from src.postprocess import PostProcessResult, postprocess_prediction

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Optional Hugging Face ZeroGPU decorator support
try:
    import spaces  # type: ignore

    gpu_decorator = spaces.GPU(duration=90)
except ImportError:

    def gpu_decorator(fn):  # type: ignore
        return fn


# ==================== Configuration (Environment Variables) ====================
BASE_MODEL_ID: str = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen2.5-VL-7B-Instruct")
HF_REPO_ID: str = os.environ.get("HF_REPO_ID", "").strip()
HF_TOKEN: Optional[str] = os.environ.get("HF_TOKEN") or None
LOAD_IN_4BIT: bool = os.environ.get("LOAD_IN_4BIT", "true").lower() == "true"
MAX_NEW_TOKENS: int = int(os.environ.get("MAX_NEW_TOKENS", "512"))

# Image quality thresholds
MIN_IMAGE_DIM: int = 100
BLUR_WARN_THRESHOLD: float = 25.0
BLUR_HARD_REJECT_THRESHOLD: float = 5.0


# ==================== Image Quality Check ====================
def check_image_quality(image: Image.Image) -> tuple[bool, Optional[str], float]:
    """Check whether the uploaded image is too small, blank, or overly blurry.

    Uses edge-response variance (3x3 Laplacian kernel) on a grayscale copy.

    Returns:
        Tuple of `(is_usable, warning_or_error_message, sharpness_score)`.
    """
    width, height = image.size
    if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
        return (
            False,
            f"Ảnh có độ phân giải quá thấp ({width}x{height}px). "
            f"Vui lòng tải lên ảnh rõ nét tối thiểu {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM}px.",
            0.0,
        )

    gray = image.convert("L")
    # Resize large images for fast, consistent sharpness estimation
    max_side = 800
    if max(gray.size) > max_side:
        gray.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)

    arr = np.asarray(gray, dtype=np.float32)
    # 5-point discrete Laplacian on interior pixels (avoids border artifacts & uint8 clipping)
    laplacian = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    sharpness = float(laplacian.var())

    if sharpness < BLUR_HARD_REJECT_THRESHOLD:
        return (
            False,
            f"Ảnh quá mờ hoặc gần như trống (điểm độ nét = {sharpness:.1f}). "
            "Vui lòng chụp lại hóa đơn rõ nét và đủ sáng.",
            sharpness,
        )

    if sharpness < BLUR_WARN_THRESHOLD:
        return (
            True,
            f"Cảnh báo: Ảnh hơi mờ (điểm độ nét = {sharpness:.1f}), "
            "kết quả trích xuất có thể bị sai lệch — khuyến nghị kiểm tra lại.",
            sharpness,
        )

    return (True, None, sharpness)


# ==================== Model Loading ====================
@lru_cache(maxsize=1)
def load_vlm_model() -> tuple[Any, Any, str]:
    """Load base VLM and optional LoRA adapter from `HF_REPO_ID`.

    Returns:
        Tuple of `(model, processor, model_status_label)`.
    """
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    has_cuda = torch.cuda.is_available()
    dtype = (
        torch.bfloat16
        if (has_cuda and torch.cuda.is_bf16_supported())
        else (torch.float16 if has_cuda else torch.float32)
    )

    quant_config = None
    if has_cuda and LOAD_IN_4BIT:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )

    logger.info("Loading base model: %s (cuda=%s, 4bit=%s)", BASE_MODEL_ID, has_cuda, bool(quant_config))
    processor = AutoProcessor.from_pretrained(
        HF_REPO_ID or BASE_MODEL_ID,
        token=HF_TOKEN,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=quant_config,
        torch_dtype=dtype,
        device_map="auto" if has_cuda else None,
        token=HF_TOKEN,
    )

    if HF_REPO_ID:
        logger.info("Loading LoRA adapter from HF Hub: %s", HF_REPO_ID)
        model = PeftModel.from_pretrained(model, HF_REPO_ID, token=HF_TOKEN)
        status_label = f"Base: `{BASE_MODEL_ID}` + LoRA: `{HF_REPO_ID}`"
    else:
        logger.warning("HF_REPO_ID is not set. Running base model in zero-shot mode.")
        status_label = f"Base (Zero-shot): `{BASE_MODEL_ID}` (chưa cấu hình `HF_REPO_ID`)"

    model.eval()
    return model, processor, status_label


# ==================== HTML Status Renderers ====================
def _render_validation_badge(
    *,
    is_valid: bool,
    latency_sec: Optional[float] = None,
    sharpness: Optional[float] = None,
    error_msg: Optional[str] = None,
) -> str:
    """Render styled HTML card for Pydantic validation status."""
    meta_parts: list[str] = []
    if latency_sec is not None:
        meta_parts.append(f"Thời gian: <b>{latency_sec:.2f}s</b>")
    if sharpness is not None:
        meta_parts.append(f"Độ nét ảnh: <b>{sharpness:.1f}</b>")
    meta_html = f"<div style='font-size:12px;opacity:0.85;margin-top:4px;'>{' · '.join(meta_parts)}</div>" if meta_parts else ""

    if is_valid:
        return (
            "<div style='padding:12px 16px;border-radius:10px;border:1px solid #16a34a;"
            "background:#f0fdf4;color:#14532d;'>"
            "<div style='font-weight:700;font-size:15px;'>✅ Xác thực Pydantic: HỢP LỆ</div>"
            "<div style='font-size:13px;margin-top:2px;'>JSON đầu ra khớp hoàn toàn với schema <code>InvoiceSchema</code>.</div>"
            f"{meta_html}</div>"
        )

    safe_err = html.escape(error_msg or "Model trả về JSON không hợp lệ hoặc sai schema.")
    return (
        "<div style='padding:12px 16px;border-radius:10px;border:1px solid #dc2626;"
        "background:#fef2f2;color:#7f1d1d;'>"
        "<div style='font-weight:700;font-size:15px;'>❌ Xác thực Pydantic: KHÔNG HỢP LỆ</div>"
        f"<div style='font-size:13px;margin-top:4px;'>{safe_err}</div>"
        f"{meta_html}</div>"
    )


def _render_accounting_alert(
    result: Optional[PostProcessResult],
    blur_warning: Optional[str] = None,
) -> str:
    """Render styled HTML alert box from `src/postprocess.py` accounting checks."""
    blur_html = ""
    if blur_warning:
        blur_html = (
            "<div style='padding:10px 14px;border-radius:8px;border:1px solid #d97706;"
            "background:#fffbeb;color:#78350f;margin-bottom:10px;font-size:13px;'>"
            f"📷 {html.escape(blur_warning)}</div>"
        )

    if result is None:
        return blur_html

    if not result.needs_human_review:
        return (
            f"{blur_html}"
            "<div style='padding:12px 16px;border-radius:10px;border:1px solid #0284c7;"
            "background:#f0f9ff;color:#0c4a6e;'>"
            "<div style='font-weight:700;font-size:15px;'>🧾 Kiểm tra kế toán: KHỚP CHÍNH XÁC</div>"
            "<div style='font-size:13px;margin-top:2px;'>"
            "Tổng tiền các món + thuế/phí dịch vụ khớp với <code>total_price</code>. Không cần người kiểm tra lại."
            "</div></div>"
        )

    reasons_li = "".join(
        f"<li style='margin-top:4px;'>{html.escape(reason)}</li>"
        for reason in (result.review_reasons or ["Cần kiểm tra thủ công."])
    )
    return (
        f"{blur_html}"
        "<div style='padding:12px 16px;border-radius:10px;border:1px solid #ea580c;"
        "background:#fff7ed;color:#7c2d12;'>"
        "<div style='font-weight:700;font-size:15px;'>⚠️ Cần người kiểm tra lại (needs_human_review = True)</div>"
        f"<ul style='margin:6px 0 0 18px;padding:0;font-size:13px;'>{reasons_li}</ul>"
        "</div>"
    )


# ==================== Inference Pipeline ====================
@gpu_decorator
def extract_invoice(image: Optional[Image.Image]) -> tuple[dict[str, Any], str, str, str]:
    """Run end-to-end VLM extraction + Pydantic validation + accounting cross-check.

    Returns:
        Tuple of `(json_output, validation_html, accounting_html, raw_output)`.
    """
    if image is None:
        return (
            {},
            _render_validation_badge(
                is_valid=False,
                error_msg="Chưa có ảnh đầu vào. Vui lòng upload ảnh hóa đơn hoặc chọn ảnh mẫu bên trái.",
            ),
            "",
            "",
        )

    rgb_image = image.convert("RGB")
    is_usable, quality_msg, sharpness = check_image_quality(rgb_image)
    if not is_usable:
        return (
            {"error": quality_msg},
            _render_validation_badge(
                is_valid=False,
                sharpness=sharpness,
                error_msg=quality_msg,
            ),
            _render_accounting_alert(None, blur_warning=quality_msg),
            "",
        )

    start_time = time.perf_counter()
    try:
        model, processor, _ = load_vlm_model()

        formatted = format_cord_sample_to_messages(
            {"image": rgb_image},
            system_prompt=SYSTEM_PROMPT,
            user_prompt=USER_PROMPT,
            include_assistant=False,
            include_image=True,
        )
        messages = formatted["messages"]

        prompt_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = processor(
            text=[prompt_text],
            images=[rgb_image],
            padding=True,
            return_tensors="pt",
        )
        device = next(model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
            )

        generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
        raw_text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

    except Exception as exc:
        latency = time.perf_counter() - start_time
        logger.exception("Inference failed")
        err_msg = f"Lỗi trong quá trình suy luận model: {type(exc).__name__}: {exc}"
        return (
            {"error": err_msg},
            _render_validation_badge(
                is_valid=False,
                latency_sec=latency,
                sharpness=sharpness,
                error_msg=err_msg,
            ),
            _render_accounting_alert(None, blur_warning=quality_msg),
            "",
        )

    latency = time.perf_counter() - start_time
    post_res = postprocess_prediction(raw_text)

    if post_res.is_valid_json and post_res.invoice is not None:
        json_payload = post_res.invoice.model_dump()
    else:
        json_payload = {
            "error": post_res.error or "Không thể parse JSON hợp lệ từ output của model.",
            "raw_excerpt": raw_text[:500],
        }

    validation_html = _render_validation_badge(
        is_valid=post_res.is_valid_json,
        latency_sec=latency,
        sharpness=sharpness,
        error_msg=post_res.error,
    )
    accounting_html = _render_accounting_alert(post_res, blur_warning=quality_msg)

    return (json_payload, validation_html, accounting_html, raw_text)


# ==================== Gradio UI ====================
def _get_example_images() -> list[list[str]]:
    """Collect sample receipt images from `app/examples/`."""
    examples_dir = APP_DIR / "examples"
    if not examples_dir.exists():
        return []
    files = sorted(
        str(p)
        for p in examples_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    return [[f] for f in files]


def build_demo() -> gr.Blocks:
    """Build the 2-column Gradio Blocks interface."""
    adapter_info = (
        f"`{HF_REPO_ID}`"
        if HF_REPO_ID
        else "Chưa đặt `HF_REPO_ID` (đang dùng base model zero-shot)"
    )

    with gr.Blocks(
        title="Invoice VLM Parser — Document AI Demo",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown(
            f"""
            # 🧾 Invoice VLM Parser — Trích xuất Hóa đơn sang JSON chuẩn
            Ứng dụng **Document AI** sử dụng Vision-Language Model (`{BASE_MODEL_ID}`) kết hợp LoRA adapter ({adapter_info}),
            tự động xác thực schema bằng **Pydantic v2** và kiểm tra chéo logic kế toán.
            """
        )

        with gr.Row(equal_height=False):
            # ---------- Left Column: Upload & Examples ----------
            with gr.Column(scale=5):
                image_input = gr.Image(
                    type="pil",
                    label="Ảnh hóa đơn / biên lai",
                    height=460,
                )
                with gr.Row():
                    extract_btn = gr.Button("🚀 Trích xuất hóa đơn", variant="primary", scale=3)
                    clear_btn = gr.Button("🗑️ Xóa", variant="secondary", scale=1)

                examples = _get_example_images()
                if examples:
                    gr.Examples(
                        examples=examples,
                        inputs=[image_input],
                        label="Ảnh hóa đơn mẫu (bấm để thử ngay)",
                    )

            # ---------- Right Column: Validation, Alerts & JSON ----------
            with gr.Column(scale=6):
                validation_status = gr.HTML(
                    value=(
                        "<div style='padding:12px 16px;border-radius:10px;border:1px dashed #94a3b8;"
                        "color:#475569;font-size:13px;'>"
                        "Tải ảnh hóa đơn hoặc chọn ảnh mẫu bên trái rồi bấm <b>Trích xuất hóa đơn</b>."
                        "</div>"
                    )
                )
                accounting_alert = gr.HTML(value="")
                json_output = gr.JSON(label="Kết quả JSON chuẩn (InvoiceSchema)")

                with gr.Accordion("Xem Raw Output từ Model", open=False):
                    raw_output = gr.Code(label="Raw text", language="json", lines=10)

        extract_btn.click(
            fn=extract_invoice,
            inputs=[image_input],
            outputs=[json_output, validation_status, accounting_alert, raw_output],
        )

        clear_btn.click(
            fn=lambda: (None, {}, "", "", ""),
            inputs=[],
            outputs=[image_input, json_output, validation_status, accounting_alert, raw_output],
        )

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )
