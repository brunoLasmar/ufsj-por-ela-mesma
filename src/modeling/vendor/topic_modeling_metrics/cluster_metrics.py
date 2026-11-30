# Adapted from antonio258/topic_modeling_metrics at c09db2acd292af79de8bf6668f7cdf018b6826a3.
# Copyright (c) 2024 Antônio Pereira; see LICENSE in this directory.
import numpy as np
from sklearn.metrics import (
    calinski_harabasz_score,
    pairwise_distances,
    silhouette_samples,
)


class ClusterMetrics:
    def __init__(self, embeddings: np.ndarray, labels: np.ndarray):
        self.embeddings = np.asarray(embeddings, dtype=float)
        self.labels = np.asarray(labels)

        if self.embeddings.ndim != 2 or not np.isfinite(self.embeddings).all():
            raise ValueError("Embeddings devem ser uma matriz 2D com valores finitos.")
        if self.labels.ndim != 1 or len(self.labels) != len(self.embeddings):
            raise ValueError("Deve haver exatamente um rótulo para cada embedding.")
        if len(self.labels) < 3:
            raise ValueError("São necessários pelo menos três documentos para métricas de cluster.")

        unique_labels = np.unique(self.labels)
        if len(unique_labels) < 2 or len(unique_labels) >= len(self.labels):
            raise ValueError(
                "As métricas exigem entre dois e n-1 clusters com pelo menos dois documentos."
            )

    def silhouette_by_document(self) -> np.ndarray:
        return silhouette_samples(self.embeddings, self.labels, metric="cosine")

    def silhouette(self) -> float:
        return float(self.silhouette_by_document().mean())

    def calinski(self) -> float:
        return float(calinski_harabasz_score(self.embeddings, self.labels))

    def beta_cv(self) -> float:
        distances = pairwise_distances(self.embeddings, metric="euclidean")
        same_cluster = self.labels[:, None] == self.labels[None, :]
        np.fill_diagonal(same_cluster, False)

        within_distance = float(distances[same_cluster].sum())
        between_distance = float(distances[~same_cluster].sum())
        _, cluster_sizes = np.unique(self.labels, return_counts=True)
        sample_count = len(self.labels)
        within_pairs = int(np.sum(cluster_sizes * (cluster_sizes - 1)))
        between_pairs = int(np.sum(cluster_sizes * (sample_count - cluster_sizes)))

        if within_pairs == 0 or between_pairs == 0 or between_distance == 0:
            raise ValueError("BetaCV não pode ser calculado para esses clusters.")

        return (within_distance / within_pairs) / (between_distance / between_pairs)
