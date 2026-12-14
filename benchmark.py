from sklearn.metrics import rand_score, adjusted_rand_score
import time
from main import Dbscan
from sklearn.datasets import load_iris, load_digits
from sklearn.cluster import DBSCAN
from typing import Sequence
from collections import Counter

def compare_results(my_labels: Sequence[int], sk_labels: Sequence[int]) -> float:
    ri = rand_score(my_labels, sk_labels)
    ari = adjusted_rand_score(my_labels, sk_labels)

    print("RI: ", ri)
    print("ARI: ", ari)

    return ari


def benchmark(X: Sequence[Sequence[float]], eps: float, min_samples: int) -> None:
    start = time.perf_counter()
    result = Dbscan(eps = eps, min_samples=min_samples).fit(X)
    end = time.perf_counter() - start

    start_sk = time.perf_counter()
    result_sk = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    end_sk = time.perf_counter() - start_sk

    compare_results(result, result_sk)
    print("moj rozklad grup: ", Counter(result))
    print("sk rozklad grup: ", Counter(result_sk))
    print("czas własny [s]: ", end, ", czas z sk [s]: ", end_sk)



X = load_iris().data
benchmark(X, eps=0.5, min_samples = 5)

X_digits = load_digits().data
benchmark(X_digits, eps=25, min_samples=5)