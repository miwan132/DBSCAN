import unittest
from main import Dbscan
from sklearn.datasets import load_iris, load_digits
from sklearn.cluster import DBSCAN

class TestDBScan(unittest.TestCase):
    def test_dbscan(self):
        points = [[0, 0], [0, 0.2], [0.2, 0], [10, 10], [10, 10.2], [10.2, 10], [50, 50]]
        result = Dbscan(eps=1, min_samples = 2).fit(points)
        self.assertEqual(result, [0, 0, 0, 1, 1, 1, -1])

    def test_get_neighbors(self):
        points = [[0,0], [0,1], [10,10]]
        result = Dbscan(eps=1.5, min_samples = 2).get_neighbors(points, 0)
        self.assertEqual(result, [0,1])

    def test_noise_input(self):
        points = [[10,10], [110, 110], [210, 210]]
        result = Dbscan(eps =1, min_samples = 2).fit(points)
        self.assertEqual(result, [-1, -1, -1])

    def test_empty(self):
        points = []
        result = Dbscan(eps = 1, min_samples = 2).fit(points)
        self.assertEqual(result, [])

    def test_iris_vs_sklearn(self):
        X = load_iris().data
        my_result = Dbscan(eps = 0.5, min_samples = 5).fit(X)
        sklearn_result = DBSCAN(eps = 0.5, min_samples = 5).fit_predict(X)
        self.assertEqual(my_result, list(sklearn_result))

    def test_digits_sklearn(self):
        X = load_digits().data[:200]
        my_result = Dbscan(eps=25, min_samples=5).fit(X)
        sklearn_result = DBSCAN(eps=25, min_samples = 5).fit_predict(X)
        self.assertEqual(my_result, list(sklearn_result))


if __name__ == "__main__":
    unittest.main()