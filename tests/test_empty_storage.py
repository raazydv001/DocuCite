
import unittest

from unittest.mock import Mock, patch

from rag.retriever import retrieve_documents
from rag.vector_store import store_chunks, clear_collection


class TestEmptyStorage(unittest.TestCase):

    @patch("rag.retriever.get_embeddings")
    @patch("rag.retriever.get_collection")
    def test_retrieval_from_empty_database(
        self,
        mock_collection,
        mock_embeddings
    ):

        empty_database = Mock()

        empty_database.count.return_value = 0

        mock_collection.return_value = empty_database

        result = retrieve_documents(
            question="Explain Java inheritance."
        )

        self.assertEqual(result, [])

        # Gemini should not be called for empty storage.
        mock_embeddings.assert_not_called()


    @patch("rag.vector_store.get_collection")
    def test_store_empty_chunks(self, mock_collection):

        with self.assertRaises(ValueError):

            store_chunks([])

        # Database should not be accessed.
        mock_collection.assert_not_called()


    @patch("rag.vector_store.get_collection")
    def test_store_only_empty_text(self, mock_collection):

        chunks = [
            {
                "text": "   ",
                "metadata": {}
            }
        ]

        with self.assertRaises(ValueError):

            store_chunks(chunks)

        mock_collection.assert_not_called()


    @patch("rag.vector_store.get_collection")
    def test_clear_empty_database(self, mock_collection):

        empty_database = Mock()

        empty_database.get.return_value = {
            "ids": []
        }

        mock_collection.return_value = empty_database

        deleted_count = clear_collection()

        self.assertEqual(deleted_count, 0)


if __name__ == "__main__":
    unittest.main()
