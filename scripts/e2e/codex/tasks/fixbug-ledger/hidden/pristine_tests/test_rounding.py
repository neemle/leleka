import unittest
from decimal import Decimal

from ledger.rounding import quantum, round_decimal, round_half_even, round_to_increment


class QuantumTests(unittest.TestCase):
    def test_quantum_values(self):
        self.assertEqual(quantum(2), Decimal("0.01"))
        self.assertEqual(quantum(0), Decimal("1"))
        self.assertEqual(quantum(3), Decimal("0.001"))


class HalfEvenTests(unittest.TestCase):
    def test_ties_go_to_even_digit(self):
        self.assertEqual(round_half_even(Decimal("0.125")), Decimal("0.12"))
        self.assertEqual(round_half_even(Decimal("0.135")), Decimal("0.14"))
        self.assertEqual(round_half_even(Decimal("0.145")), Decimal("0.14"))

    def test_ties_that_floats_cannot_represent(self):
        self.assertEqual(round_half_even(Decimal("2.675")), Decimal("2.68"))
        self.assertEqual(round_half_even(Decimal("1.015")), Decimal("1.02"))

    def test_not_a_tie(self):
        self.assertEqual(round_half_even(Decimal("2.6751")), Decimal("2.68"))
        self.assertEqual(round_half_even(Decimal("2.6749")), Decimal("2.67"))

    def test_result_has_requested_places(self):
        self.assertEqual(str(round_half_even(Decimal("3"), 2)), "3.00")
        self.assertEqual(str(round_half_even(Decimal("2.5"), 0)), "2")


class RoundDecimalTests(unittest.TestCase):
    def test_modes(self):
        value = Decimal("2.675")
        self.assertEqual(round_decimal(value, 2, "half_up"), Decimal("2.68"))
        self.assertEqual(round_decimal(value, 2, "down"), Decimal("2.67"))
        self.assertEqual(round_decimal(value, 2, "up"), Decimal("2.68"))
        self.assertEqual(round_decimal(Decimal("-2.671"), 2, "floor"), Decimal("-2.68"))
        self.assertEqual(round_decimal(Decimal("-2.679"), 2, "ceiling"), Decimal("-2.67"))

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            round_decimal(Decimal("1.00"), 2, "sideways")


class IncrementTests(unittest.TestCase):
    def test_cash_rounding(self):
        step = Decimal("0.05")
        self.assertEqual(round_to_increment(Decimal("1.02"), step), Decimal("1.00"))
        self.assertEqual(round_to_increment(Decimal("1.03"), step), Decimal("1.05"))
        self.assertEqual(round_to_increment(Decimal("1.075"), step, "down"), Decimal("1.05"))

    def test_increment_must_be_positive(self):
        with self.assertRaises(ValueError):
            round_to_increment(Decimal("1"), Decimal("0"))


if __name__ == "__main__":
    unittest.main()
