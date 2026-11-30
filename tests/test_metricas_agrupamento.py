import unittest

import numpy as np

from src.modeling.metricas_agrupamento import calculate_cluster_metrics


class ClusterMetricTests(unittest.TestCase):
    def setUp(self):
        self.embeddings = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.1],
                [0.1, 0.0],
                [3.0, 3.0],
                [3.0, 3.1],
                [3.1, 3.0],
                [9.0, 9.0],
            ]
        )
        self.labels = [0, 0, 0, 1, 1, 1, -1]

    def test_computes_global_metrics_with_and_without_noise(self):
        global_results, _ = calculate_cluster_metrics(self.embeddings, self.labels)

        self.assertEqual(
            [result["scenario"] for result in global_results],
            ["including_noise", "excluding_noise"],
        )
        for result in global_results:
            self.assertTrue(np.isfinite(result["silhouette"]))
            self.assertTrue(np.isfinite(result["calinski_harabasz"]))
            self.assertTrue(np.isfinite(result["beta_cv"]))

    def test_reports_topic_level_silhouette_and_outlier_scenario(self):
        _, topic_results = calculate_cluster_metrics(self.embeddings, self.labels)
        included = [row for row in topic_results if row["scenario"] == "including_noise"]
        excluded = [row for row in topic_results if row["scenario"] == "excluding_noise"]

        self.assertEqual({row["topic_id"] for row in included}, {-1, 0, 1})
        self.assertEqual({row["topic_id"] for row in excluded}, {0, 1})
        self.assertEqual(sum(row["document_count"] for row in excluded), 6)

    def test_rejects_mismatched_labels(self):
        with self.assertRaisesRegex(ValueError, "corresponder"):
            calculate_cluster_metrics(self.embeddings, self.labels[:-1])


if __name__ == "__main__":
    unittest.main()
