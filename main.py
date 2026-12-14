import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_blobs, load_iris
import math
import numpy as np
from typing import Sequence
from sklearn.cluster import KMeans

class Dbscan:
    def __init__(self, eps: float, min_samples: int) -> None:
        self.eps: float = eps
        self.min_samples: int = min_samples
        self.labels: list[int] = []

    def euclidean_distance(self, p1: Sequence[float], p2: Sequence[float]) -> float:
        distance =0
        for i in range(len(p1)):
            distance += (p1[i] - p2[i])**2
        result = math.sqrt(distance)
        return result

    def get_neighbors(self, data: Sequence[Sequence[float]], point_idx: int) -> list[int]:
        neighbors =[]
        for x in range(len(data)):
            result = self.euclidean_distance(data[x], data[point_idx])
            if result <= self.eps:
                neighbors.append(x)
        return neighbors

    def expand_cluster(self, data: Sequence[Sequence[float]], point_idx: int, neighbors: list[int], cluster_id: int) -> None:
        self.labels[point_idx] = cluster_id
        i=0
        while i < len(neighbors):
            neighbor_idx = neighbors[i]
            if self.labels[neighbor_idx] == -1:
                self.labels[neighbor_idx] = cluster_id
            elif self.labels[neighbor_idx] == None:
                self.labels[neighbor_idx] = cluster_id
                new_neighbors = self.get_neighbors(data, neighbor_idx)
                if len(new_neighbors) >= self.min_samples:
                    neighbors.extend(new_neighbors)
            i+=1

    def fit(self, data: Sequence[Sequence[float]]) -> list[int]:
        self.labels = [None] * len(data)
        cluster_id =0
        for idx in range(len(data)):
            if self.labels[idx] is not None:
                continue
            new_neighbors = self.get_neighbors(data, idx)
            if len(new_neighbors) < self.min_samples:
                self.labels[idx] = -1
            else:
                self.expand_cluster(data, idx, new_neighbors, cluster_id)
                cluster_id += 1
        return self.labels

if __name__ == "__main__":
    iris = load_iris()
    X = iris.data
    y = iris.target

    model = Dbscan(eps = 0.5, min_samples = 5)
    result = model.fit(X)

    fig = plt.figure(figsize=(8, 5))
    fig.set_facecolor("#1b212c")
    ax = fig.add_subplot(projection="3d")
    ax.set_facecolor("#1b212c")
    ax.tick_params(colors="#ffffff")
    ax.scatter(X[:, 0], X[:, 2], X[:, 3], s=30, c=result, edgecolors="k", alpha=0.8, cmap = "viridis")
    ax.set_title("Wyniki", color="#ffffff")
    ax.set_xlabel("Długość działki kielicha", color="#ffffff")
    ax.set_ylabel("Długość płatka", color="#ffffff")
    ax.set_zlabel("Szerokość płatka", color="#ffffff")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.show()

    X_moon,_ = make_moons(n_samples = 300, noise = 0.07, random_state = 42)
    eps_list = [0.08, 0.2, 0.5]
    fig = plt.figure(figsize=(15, 4))
    fig.set_facecolor("#1b212c")

    for nr, eps in enumerate(eps_list, start=1):
        ax = plt.subplot(1, 3, nr)
        ax.set_facecolor("#1b212c")

        labels = Dbscan(eps=eps, min_samples=5).fit(X_moon)
        ax.scatter(X_moon[:, 0], X_moon[:, 1], c=labels)

        ax.set_title(f"DBSCAN (eps={eps})", color="white")
        ax.set_xlabel("X1", color="white")
        ax.set_ylabel("X2", color="white")
        ax.tick_params(colors="white")

    plt.tight_layout()
    plt.show()
    
    dbscan_labels = Dbscan(eps=0.2, min_samples=5).fit(X_moon)
    kmeans_labels = KMeans(n_clusters=2, random_state=42).fit_predict(X_moon)

    fig = plt.figure(figsize=(10, 4))
    fig.set_facecolor("#1b212c")

    ax1 = plt.subplot(1, 2, 1)
    ax1.set_facecolor("#1b212c")

    ax1.scatter(X_moon[:, 0], X_moon[:, 1], c=dbscan_labels)

    ax1.set_title("DBSCAN", color="white")
    ax1.set_xlabel("X1", color="white")
    ax1.set_ylabel("X2", color="white")
    ax1.tick_params(colors="white")

    ax2 = plt.subplot(1, 2, 2)
    ax2.set_facecolor("#1b212c")

    ax2.scatter(X_moon[:, 0], X_moon[:, 1], c=kmeans_labels)

    ax2.set_title("K-Means", color="white")
    ax2.set_xlabel("X1", color="white")
    ax2.set_ylabel("X2", color="white")
    ax2.tick_params(colors="white")

    plt.tight_layout()
    plt.show()