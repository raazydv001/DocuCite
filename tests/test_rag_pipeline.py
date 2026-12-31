
import unittest

from types import SimpleNamespace
from unittest.mock import patch, Mock

from rag.pipeline import answer_question


class TestRAGPipeline(unittest.TestCase):

    def test_empty_question(self):

        with self.assertRaises(ValueError):

            answer_question("")


    @patch("rag.pipeline.get_llm")
    @patch("rag.pipeline.retrieve_documents")
    def test_empty_retrieval(
        self,
        mock_retriever,
        mock_llm
    ):

        mock_retriever.return_value = []

        result = answer_question(
            "Explain Java inheritance."
        )

        self.assertEqual(result["sources"], [])

        self.assertEqual(
            result["retrieved_documents"],
            []
        )

        self.assertIn(
            "No relevant document chunks",
            result["answer"]
        )

        # Gemini should not be called.
        mock_llm.assert_not_called()


    @patch("rag.pipeline.get_llm")
    @patch("rag.pipeline.retrieve_documents")
    def test_successful_answer(
        self,
        mock_retriever,
        mock_get_llm
    ):

        mock_retriever.return_value = [
            {
                "text": (
                    "Inheritance allows one class to "
                    "acquire properties of another class."
                ),
                "metadata": {
                    "source": "Java_Notes.pdf",
                    "page": 4,
                    "chunk_id": 1
                },
                "distance": 0.15
            }
        ]

        fake_llm = Mock()

        fake_llm.invoke.return_value = SimpleNamespace(
            content="Inheritance allows code reuse in Java."
        )

        mock_get_llm.return_value = fake_llm

        result = answer_question(
            "What is inheritance in Java?"
        )

        self.assertEqual(
            result["answer"],
            "Inheritance allows code reuse in Java."
        )

        self.assertEqual(
            result["sources"][0]["source"],
            "Java_Notes.pdf"
        )

        self.assertEqual(
            result["sources"][0]["page"],
            4
        )

        # Check that the prompt contained document context.
        prompt = fake_llm.invoke.call_args.args[0]

        self.assertIn("Java_Notes.pdf", prompt)
        self.assertIn("Inheritance", prompt)


if __name__ == "__main__":
    unittest.main()
