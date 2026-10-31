import unittest

from textkit import snake_case, title_case, top_words, word_frequencies


class CasingTests(unittest.TestCase):
    def test_title_case_keeps_small_words(self):
        self.assertEqual(title_case("the lord of the rings"), "The Lord of the Rings")

    def test_snake_case_from_camel(self):
        self.assertEqual(snake_case("parseHttpResponse"), "parse_http_response")

    def test_snake_case_from_kebab(self):
        self.assertEqual(snake_case("Some-Mixed words_here"), "some_mixed_words_here")


class StatsTests(unittest.TestCase):
    def test_frequencies(self):
        self.assertEqual(word_frequencies("It is, it IS!"), {"it": 2, "is": 2})

    def test_top_words_tie_order(self):
        self.assertEqual(top_words("b a b a c", 2), [("a", 2), ("b", 2)])


if __name__ == "__main__":
    unittest.main()
