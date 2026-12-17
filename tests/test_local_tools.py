import unittest

from task3_ai_agent.tools import calculate, read_local_file


class LocalToolTests(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(calculate("(12 + 8) * 3"), "60")

    def test_calculator_rejects_code(self):
        with self.assertRaises((ValueError, SyntaxError)):
            calculate("__import__('os').system('echo unsafe')")

    def test_file_reader_sample(self):
        text = read_local_file("example_notes.txt")
        self.assertIn("Retrieval-Augmented Generation", text)

    def test_file_reader_blocks_parent_directory(self):
        with self.assertRaises(ValueError):
            read_local_file("../.env.example")

    def test_file_reader_rejects_absolute_path(self):
        with self.assertRaises(ValueError):
            read_local_file("/etc/passwd")


if __name__ == "__main__":
    unittest.main()
