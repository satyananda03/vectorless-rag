"""Transkripsi satu slide oleh VLM: gambar slide + text layer → Markdown dan tabel terstruktur.

Porting ``parser_references/pdf/slides/transcriber.py``. Modelnya ``vlm.get_vlm`` (retry dari
``MAX_RETRIES``), sama dengan deskripsi figure. Yang tidak ikut: perbaikan LaTeX-escape dan
pengecualian ``temperature`` per model; tambahkan bila slide berisi rumus atau model menolaknya.
"""
import logging
from functools import cache
from pathlib import Path
from typing import Any
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from openai import LengthFinishReasonError
from pydantic import BaseModel, Field, ValidationError
from ....config import settings
from ....prompts import load_prompt
from ....vlm import get_vlm

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).resolve().parent / "prompt.yaml"
INVALID_OUTPUT_ERRORS = (ValidationError, OutputParserException, LengthFinishReasonError)
REASK_PROMPT = (
    "Your previous reply was rejected because it does not match the required output schema :\n"
    "{error}\n\n"
    "Answer the same request again. Return every required field, each at the nesting level the schema defines, and nothing else."
)


class SlideTable(BaseModel):
    caption: str = Field(
        description="The table's own title or heading as printed on the slide; the slide title when the table has none."
    )
    columns: list[str] = Field(
        description=(
            "Column headers, left to right, exactly as printed. The first entry is the header of the row-label column, "
            "\"\" when that cell is empty."
        )
    )
    rows: list[list[str]] = Field(
        description=(
            "One list per row, top to bottom, one cell per column in the order of `columns`; \"\" for an empty cell. "
            "Keep units and footnote markers (*, **) in the cell where they are printed."
        )
    )
    footnotes: list[str] = Field(
        default_factory=list,
        description="Notes and source lines printed for this table (e.g. '*) Data dari BPS', 'Sumber: BPS 2025'), verbatim.",
    )


class SlideTranscription(BaseModel):
    markdown: str = Field(
        description="All slide content that is not inside `tables`, as Markdown following the instructions. Never repeat a table cell here."
    )
    tables: list[SlideTable] = Field(
        default_factory=list,
        description=(
            "Every grid on the slide: values read by row AND column, i.e. cells aligned under shared column headers and beside shared row labels (printed tables, scorecards, matrices such as years x attributes). "
            "NOT tables: charts, org charts, flows, timelines drawn along a line, plain lists, or cards without shared headers. "
            "Empty when the slide has no grid."
        ),
    )


@cache
def _vlm() -> Runnable:
    """A vision-capable chat model, uncapped: a ``max_tokens`` cap truncates the structured output."""
    settings.require("vlm")
    return get_vlm(settings.vlm_model, base_url=settings.vlm_binding_host,
                   api_key=settings.vlm_binding_api_key, timeout=settings.vlm_timeout)


async def _ask(llm: Runnable, messages: list[BaseMessage]) -> Any:
    """``llm.ainvoke(messages)``, once more when the reply breaks its schema.

    The retry carries the validation error (:data:`REASK_PROMPT`), so it is a new
    request the model can correct itself on. A second invalid reply propagates.
    """
    try:
        return await llm.ainvoke(messages)
    except INVALID_OUTPUT_ERRORS as e:
        logger.warning(f"invalid structured output, asking again with the error: {str(e)[:500]}")
        feedback = HumanMessage(content=REASK_PROMPT.format(error=str(e)[:2000]))
        return await llm.ainvoke([*messages, feedback])


def slide_transcription_chain() -> Runnable:
    """Vision chain for one whole slide: Markdown text plus each grid as a structured table."""
    cfg = load_prompt("slide_transcription", PROMPT_PATH)
    prompt = ChatPromptTemplate.from_messages([
        ("system", cfg["system_prompt"]),
        ("human", [
            {"type": "text", "text": cfg["user_prompt"]},
            {"type": "image_url", "image_url": {"url": "{image_url}"}},
        ]),
    ])
    llm = _vlm().with_structured_output(SlideTranscription, strict=True)

    async def _invoke(inputs: dict[str, Any]) -> SlideTranscription:
        return await _ask(llm, prompt.format_messages(**inputs))

    return RunnableLambda(_invoke, name="slide_transcription")
