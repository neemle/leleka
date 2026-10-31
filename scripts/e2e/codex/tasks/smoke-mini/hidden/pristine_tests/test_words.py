import unittest

from textkit import count_words, truncate_words


class WordsTests(unittest.TestCase):
    def test_count_words(self):
        self.assertEqual(count_words("one two  three\nfour"), 4)

    def test_count_empty(self):
        self.assertEqual(count_words("   "), 0)

    def test_short_text_unchanged(self):
        self.assertEqual(truncate_words("one two three", 3), "one two three")

    def test_truncates_and_adds_suffix(self):
        self.assertEqual(truncate_words("one two three four five", 3), "one two three...")

    def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            truncate_words("one", 0)


if __name__ == "__main__":
    unittest.main()
