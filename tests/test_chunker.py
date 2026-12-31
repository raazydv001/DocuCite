
import unittest

from document_processing.chunker import split_documents


class TestDocumentChunker(unittest.TestCase):

    def test_empty_document_list(self):

        result = split_documents([])

        self.assertEqual(result, [])


    def test_split_long_document(self):

        documents = [
            {
                "text": "Java supports OOP. " * 150,
                "source": "Java_Notes.pdf",
                "page": 1
            }
        ]

        chunks = split_documents(documents)

        self.assertGreater(len(chunks), 1)

        for chunk in chunks:

            self.assertLessEqual(len(chunk["text"]), 1000)


    def test_metadata_preservation(self):

        documents = [
            {
                "text": "Java supports inheritance and polymorphism.",
                "source": "Java_Notes.pdf",
                "page": 5
            }
        ]

        chunks = split_documents(documents)

        self.assertEqual(
            chunks[0]["metadata"]["source"],
            "Java_Notes.pdf"
        )

        self.assertEqual(
            chunks[0]["metadata"]["page"],
            5
        )


    def test_empty_text_is_skipped(self):

        documents = [
            {
                "text": "   ",
                "source": "empty.txt",
                "page": None
            }
        ]

        chunks = split_documents(documents)

        self.assertEqual(chunks, [])


if __name__ == "__main__":
    unittest.main()
