
import unittest

from app.agents.inventory.config.llm import get_llm


class TestGroqConnection(unittest.TestCase):

    def test_groq_connection(self):
        llm = get_llm()

        response = llm.invoke([
            (
                "system",
                "You are a helpful assistant."
            ),
            (
                "human",
                "Reply with exactly: Groq connection successful."
            )
        ])

        self.assertIsInstance(response.content, str)
        self.assertTrue(response.content.strip())

        print("\nGroq connection successful!")
        print("Model response:", response.content)


if __name__ == "__main__":
    unittest.main()
