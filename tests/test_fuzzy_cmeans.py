import unittest

from fuzzy_cmeans import FuzzyCMeans, distance, load_csv


class FuzzyCMeansTests(unittest.TestCase):
    def setUp(self): self.points = [[0, 0], [0.2, 0], [5, 5], [5.2, 5], [10, 0], [10.2, 0]]

    def test_distance(self): self.assertAlmostEqual(distance([0, 0], [3, 4]), 5.0)

    def test_memberships_sum_to_one(self):
        model = FuzzyCMeans(3, max_iterations=50).fit(self.points)
        self.assertEqual(len(model.centers_), 3)
        for row in model.memberships_: self.assertAlmostEqual(sum(row), 1.0)
        predicted = model.predict_membership([[0.1, 0]])
        self.assertAlmostEqual(sum(predicted[0]), 1.0)

    def test_loader_and_validation(self):
        identifiers, points = load_csv("data/points.csv")
        self.assertEqual(len(identifiers), 9); self.assertEqual(len(points[0]), 2)
        with self.assertRaises(ValueError): FuzzyCMeans(fuzziness=1)
        with self.assertRaises(ValueError): FuzzyCMeans(4).fit([[0, 0]])


if __name__ == "__main__": unittest.main()
