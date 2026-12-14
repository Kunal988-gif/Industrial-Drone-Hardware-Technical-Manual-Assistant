"""Automated unit and end-to-end tests for the AeroVantage X9 Technical Manual RAG."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.embeddings import FakeEmbeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from aerovantage_rag.config import DEFAULT_PDF_PATH, Settings
from aerovantage_rag.generator import NOT_FOUND_TOKEN, GroundedGenerator
from aerovantage_rag.ingestion import load_and_chunk_pdf
from aerovantage_rag.pipeline import RAGPipeline
from aerovantage_rag.retriever import RetrievedChunk
from aerovantage_rag.vectorstore import build_or_load_index
from pipeline import answer as contract_answer


class ContextInspectingMockLLM(BaseChatModel):
    """Deterministic chat model mock that answers strictly from provided excerpts."""

    @property
    def _llm_type(self) -> str:
        return "context-inspecting-mock"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager=None,
        **kwargs,
    ) -> ChatResult:
        prompt_text = str(messages[-1].content)
        lowered = prompt_text.lower()

        if "err_imu_mag_07" in lowered and "diagnostic led" in lowered:
            payload = {
                "answer": (
                    "3 Rapid Red Flashes followed by 2 Solid Amber Flashes indicates a Primary IMU "
                    "Magnetometer Calibration Fault and Compass Interference Lockout (Error Code "
                    "ERR_IMU_MAG_07). Do not arm motors; relocate the aircraft at least 15 meters "
                    "away from steel structures and run 6-axis compass calibration."
                ),
                "cited_chunk_ids": ["page_12_chunk_01"],
            }
        elif "3.45 volts per cell" in lowered and ("rth" in lowered or "lipo" in lowered):
            payload = {
                "answer": (
                    "Stage 2 Forced Emergency Return-to-Home (RTH) is triggered automatically when "
                    "any cell drops to a minimum threshold of 3.45 Volts per cell."
                ),
                "cited_chunk_ids": ["page_29_chunk_01"],
            }
        elif "38 knots" in lowered and "wind" in lowered:
            payload = {
                "answer": (
                    "The AeroVantage X9 is certified for safe industrial flight operations in "
                    "maximum sustained wind speeds of 38 knots (equivalent to 70 km/h or 19.5 m/s)."
                ),
                "cited_chunk_ids": ["page_44_chunk_01"],
            }
        else:
            payload = {"answer": NOT_FOUND_TOKEN, "cited_chunk_ids": []}

        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=json.dumps(payload)))]
        )


class ConstantResponseMockLLM(BaseChatModel):
    """Mock LLM returning a fixed raw string for testing generator safeguards."""

    raw_response: str

    @property
    def _llm_type(self) -> str:
        return "constant-response-mock"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager=None,
        **kwargs,
    ) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.raw_response))]
        )


class TestConfig(unittest.TestCase):
    def test_default_pdf_path_and_api_key_fallback(self) -> None:
        with patch.dict(
            os.environ,
            {"GOOGLE_API_KEY": "", "GEMINI_API_KEY": "fallback-key"},
            clear=False,
        ):
            settings = Settings.from_env(env_file=Path("nonexistent.env"))
            self.assertEqual(settings.pdf_path, Path(DEFAULT_PDF_PATH))
            self.assertEqual(settings.require_google_api_key(), "fallback-key")

    def test_google_api_key_precedence(self) -> None:
        with patch.dict(
            os.environ,
            {"GOOGLE_API_KEY": "primary-key", "GEMINI_API_KEY": "fallback-key"},
            clear=False,
        ):
            settings = Settings.from_env(env_file=Path("nonexistent.env"))
            self.assertEqual(settings.require_google_api_key(), "primary-key")

    def test_missing_api_key_raises(self) -> None:
        with patch.dict(
            os.environ,
            {"GOOGLE_API_KEY": "", "GEMINI_API_KEY": ""},
            clear=False,
        ):
            settings = Settings.from_env(env_file=Path("nonexistent.env"))
            with self.assertRaises(RuntimeError):
                settings.require_google_api_key()


class TestIngestion(unittest.TestCase):
    def test_pdf_ingestion_isolates_technical_pages(self) -> None:
        docs = load_and_chunk_pdf(DEFAULT_PDF_PATH, chunk_size=750, chunk_overlap=100)
        self.assertGreater(len(docs), 50)

        pages_present = {doc.metadata["page"] for doc in docs}
        self.assertEqual(pages_present, set(range(1, 51)))

        # Verify repetitive corpus header/footer lines are stripped
        for doc in docs:
            self.assertNotIn("Confidential Assessment Corpus - Do Not Distribute", doc.page_content)
            self.assertNotIn("Official Reference Corpus", doc.page_content)

        by_id = {doc.metadata["chunk_id"]: doc for doc in docs}

        # Page 12: LED blink codes
        p12 = by_id["page_12_chunk_01"]
        self.assertFalse(p12.metadata["is_boilerplate"])
        self.assertIn("ERR_IMU_MAG_07", p12.page_content)
        self.assertIn("15 meters", p12.page_content)

        # Page 29: 6S LiPo thresholds
        p29 = by_id["page_29_chunk_01"]
        self.assertFalse(p29.metadata["is_boilerplate"])
        self.assertIn("3.45 Volts per cell", p29.page_content)
        self.assertIn("3.30 Volts per cell", p29.page_content)

        # Page 44: Wind speed limits
        p44 = by_id["page_44_chunk_01"]
        self.assertFalse(p44.metadata["is_boilerplate"])
        self.assertIn("38 knots", p44.page_content)
        self.assertIn("19.5 m/s", p44.page_content)


class TestRAGPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.settings = Settings(
            pdf_path=Path(DEFAULT_PDF_PATH),
            chroma_dir=Path(self._tmp_dir.name) / "chroma_db",
            collection_name="test_aerovantage_x9",
            google_api_key="test-key",
            embedding_provider="local",
            chunk_size=750,
            chunk_overlap=100,
            top_k=5,
            fetch_k=25,
            mmr_lambda=0.65,
            min_relevance_score=0.20,
        )
        self.embeddings = FakeEmbeddings(size=64)
        self.pipeline = RAGPipeline(
            settings=self.settings,
            embeddings=self.embeddings,
            llm=ContextInspectingMockLLM(),
            rebuild_index=True,
        )

    def tearDown(self) -> None:
        self._tmp_dir.cleanup()

    def test_retrieves_and_answers_page_12_led_codes(self) -> None:
        result = self.pipeline.answer(
            "What does 3 rapid red flashes followed by 2 solid amber flashes mean on the flight controller diagnostic LED?"
        )
        self.assertIn("ERR_IMU_MAG_07", result["answer"])
        self.assertIn("15 meters", result["answer"])
        self.assertIn("page_12_chunk_01", result["sources"])

    def test_retrieves_and_answers_page_29_lipo_rth(self) -> None:
        result = self.pipeline.answer(
            "At what cell voltage does Stage 2 Forced Emergency Return-to-Home (RTH) trigger on the 6S LiPo battery?"
        )
        self.assertIn("3.45 Volts per cell", result["answer"])
        self.assertIn("page_29_chunk_01", result["sources"])

    def test_retrieves_and_answers_page_44_wind_speed(self) -> None:
        result = self.pipeline.answer(
            "What is the certified maximum sustained wind speed for the AeroVantage X9?"
        )
        self.assertIn("38 knots", result["answer"])
        self.assertIn("page_44_chunk_01", result["sources"])

    def test_out_of_domain_query_returns_not_found(self) -> None:
        result = self.pipeline.answer("What is the capital city of France?")
        self.assertEqual(result, {"answer": "[not found]", "sources": []})

    def test_boilerplate_trap_query_returns_not_found(self) -> None:
        result = self.pipeline.answer(
            "What is the exact torque specification in Nm for the carbon-fiber airframe bolts?"
        )
        self.assertEqual(result, {"answer": "[not found]", "sources": []})

    def test_empty_and_whitespace_questions_return_not_found(self) -> None:
        self.assertEqual(contract_answer(""), {"answer": "[not found]", "sources": []})
        self.assertEqual(contract_answer("   \n\t "), {"answer": "[not found]", "sources": []})

    def test_index_is_reused_when_unchanged(self) -> None:
        _, _, second_build = build_or_load_index(
            settings=self.settings,
            embeddings=self.embeddings,
            rebuild=False,
        )
        self.assertFalse(second_build.rebuilt)

    def test_generator_rejects_unverified_citations(self) -> None:
        dummy_chunk = RetrievedChunk(
            chunk_id="page_44_chunk_01",
            page=44,
            content="Maximum sustained wind speed is 38 knots.",
            score=0.9,
            dense_score=0.9,
            lexical_score=0.9,
            metadata={"page": 44, "chunk_id": "page_44_chunk_01"},
        )
        gen = GroundedGenerator(
            llm=ConstantResponseMockLLM(
                raw_response=json.dumps(
                    {"answer": "38 knots", "cited_chunk_ids": ["page_99_chunk_99"]}
                )
            )
        )
        result = gen.generate("What is the wind speed limit?", [dummy_chunk])
        self.assertEqual(result, {"answer": "[not found]", "sources": []})


if __name__ == "__main__":
    unittest.main()
