"""Strictly grounded answer generation using Google Gemini."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from aerovantage_rag.config import Settings
from aerovantage_rag.retriever import RetrievedChunk

NOT_FOUND_TOKEN = "[not found]"

SYSTEM_PROMPT = """You are a strict technical manual verification assistant for the AeroVantage X9 Industrial Hexacopter.

CRITICAL GROUNDING RULES:
1. Use ONLY the retrieved context excerpts provided below from `aerovantage_x9_drone_manual_50p.pdf`.
2. NEVER use external knowledge, prior training facts, assumptions, estimates, or guesswork.
3. Many manual pages contain generic administrative boilerplate (e.g., "Overview of...", "Standard Procedural Guidelines", "establishes the baseline operational procedures... Refer to the specific numbered sections..."). Generic boilerplate that only mentions a topic name WITHOUT stating the actual specification, value, code, threshold, or procedure asked by the user does NOT answer the question.
4. If the retrieved excerpts do not directly and verifiably state the answer, you MUST output "[not found]" as the answer and an empty list [] for cited_chunk_ids.
5. Do not extrapolate, convert units not stated in the text, or invent details. Quote or faithfully restate only what is explicitly written in the supporting excerpt(s).
6. Return valid JSON matching:
   {"answer": "<grounded answer or [not found]>", "cited_chunk_ids": ["<chunk_id>", ...]}
"""


class GroundedAnswerSchema(BaseModel):
    """Structured output contract enforced on the LLM response."""

    answer: str = Field(
        description='Grounded answer text derived strictly from context, or exact "[not found]".'
    )
    cited_chunk_ids: list[str] = Field(
        default_factory=list,
        description="List of chunk_id strings from the provided context that directly support the answer.",
    )


def create_chat_model(settings: Settings) -> ChatGoogleGenerativeAI:
    """Instantiate the configured ChatGoogleGenerativeAI model."""
    api_key = settings.require_google_api_key()
    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        temperature=settings.temperature,
        google_api_key=api_key,
    )


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for chunk in chunks:
        blocks.append(
            f'<excerpt chunk_id="{chunk.chunk_id}" page="{chunk.page}" score="{chunk.score}">\n'
            f"{chunk.content}\n"
            f"</excerpt>"
        )
    return "\n\n".join(blocks)


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _parse_json_response(raw_text: str) -> GroundedAnswerSchema:
    text = raw_text.strip()
    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced_match:
        text = fenced_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            text = brace_match.group(0)

    try:
        data = json.loads(text)
        return GroundedAnswerSchema(
            answer=str(data.get("answer", NOT_FOUND_TOKEN)).strip(),
            cited_chunk_ids=[str(cid).strip() for cid in data.get("cited_chunk_ids", []) if str(cid).strip()],
        )
    except (json.JSONDecodeError, TypeError, ValueError):
        return GroundedAnswerSchema(answer=NOT_FOUND_TOKEN, cited_chunk_ids=[])


class GroundedGenerator:
    """Generates strictly grounded answers and normalizes unverifiable outputs to `[not found]`."""

    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> dict[str, Any]:
        """Produce `{"answer": <str>, "sources": [<chunk_id>, ...]}` from retrieved chunks."""
        if not chunks:
            return {"answer": NOT_FOUND_TOKEN, "sources": []}

        valid_chunk_ids = {chunk.chunk_id for chunk in chunks}
        context_block = _format_context(chunks)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Question: {question.strip()}\n\n"
                    f"Retrieved Manual Excerpts:\n{context_block}"
                )
            ),
        ]

        parsed: GroundedAnswerSchema
        if isinstance(self.llm, ChatGoogleGenerativeAI):
            structured_llm = self.llm.with_structured_output(GroundedAnswerSchema)
            result = structured_llm.invoke(messages)
            if isinstance(result, GroundedAnswerSchema):
                parsed = result
            elif isinstance(result, dict):
                parsed = GroundedAnswerSchema(**result)
            else:
                parsed = _parse_json_response(_extract_text_content(result))
        else:
            response = self.llm.invoke(messages)
            raw_text = _extract_text_content(getattr(response, "content", response))
            parsed = _parse_json_response(raw_text)

        answer_text = parsed.answer.strip()
        if (
            not answer_text
            or answer_text.lower() == NOT_FOUND_TOKEN
            or NOT_FOUND_TOKEN in answer_text.lower()
        ):
            return {"answer": NOT_FOUND_TOKEN, "sources": []}

        filtered_sources: list[str] = []
        for cid in parsed.cited_chunk_ids:
            if cid in valid_chunk_ids and cid not in filtered_sources:
                filtered_sources.append(cid)

        # Require at least one verified retrieved source supporting the answer
        if not filtered_sources:
            return {"answer": NOT_FOUND_TOKEN, "sources": []}

        return {"answer": answer_text, "sources": filtered_sources}
