import json
import tempfile
import unittest
from pathlib import Path

from src.modeling.avaliacao_topicos import (
    TopicMetricInputs,
    calculate_topic_metrics,
    load_topic_metric_inputs,
    save_topic_metrics,
)


class LoadTopicMetricInputsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name)
        (self.data_dir / "modelo_topicos_ufsj").mkdir()

        self.docs = [
            {"texto": "Texto de notícias"},
            {"texto": "Texto de boletim"},
        ]
        self.assignments = [
            {"Document": "Texto de notícias", "Topic": 0},
            {"Document": "Texto de boletim", "Topic": -1},
        ]
        self.topics = {
            "topic_representations": {
                "-1": [["ruído", 0.1]],
                "0": [["pesquisa", 0.2], ["pós graduação", 0.1]],
            }
        }
        self._write("cleaned_noticias.json", [self.docs[0]])
        self._write("cleaned_boletins.json", [self.docs[1]])
        self._write("info_documentos.json", self.assignments)
        self._write("modelo_topicos_ufsj/topics.json", self.topics)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write(self, relative_path, value):
        (self.data_dir / relative_path).write_text(
            json.dumps(value, ensure_ascii=False), encoding="utf-8"
        )

    def test_loads_metric_inputs_and_excludes_noise_words(self):
        inputs = load_topic_metric_inputs(self.data_dir)

        self.assertEqual(inputs.docs, ["Texto de notícias", "Texto de boletim"])
        self.assertEqual(inputs.topic_labels["bertopic"], [0, -1])
        self.assertEqual(
            inputs.topic_words["bertopic"],
            {"0": ["pesquisa", "pós graduação"]},
        )

    def test_rejects_misaligned_assignments(self):
        self.assignments[0]["Document"] = "Outro texto"
        self._write("info_documentos.json", self.assignments)

        with self.assertRaisesRegex(ValueError, "desalinhada"):
            load_topic_metric_inputs(self.data_dir)

    def test_calculates_diversity_and_uniqueness(self):
        topics = {
            "0": [
                "alpha",
                "beta",
                "gamma",
                "delta",
                "epsilon",
                "alpha beta",
                "beta gamma",
                "gamma delta",
                "delta epsilon",
                "epsilon alpha",
            ],
            "1": [
                "alpha",
                "zeta",
                "eta",
                "theta",
                "iota",
                "alpha zeta",
                "zeta eta",
                "eta theta",
                "theta iota",
                "iota alpha",
            ],
        }
        inputs = TopicMetricInputs(
            docs=[
                "alpha beta gamma delta epsilon zeta eta theta iota",
                "alpha beta gamma zeta eta",
                "delta epsilon theta iota",
                "",
            ],
            topic_words={"bertopic": topics},
            topic_labels={"bertopic": [0, 1]},
        )

        results = calculate_topic_metrics(inputs)

        self.assertEqual(results["topic_diversity"], 0.95)
        self.assertEqual(results["mean_topic_uniqueness"], 0.95)
        self.assertEqual(results["documents_used_for_coherence"], 3)
        self.assertEqual(results["documents_without_tokens_excluded_from_coherence"], 1)
        self.assertEqual(results["unigram_term_count_by_topic"], {"0": 5, "1": 5})
        self.assertEqual(set(results["npmi_by_topic"]), {"0", "1"})
        self.assertEqual(set(results["tfidf_coherence_by_topic"]), {"0", "1"})
        self.assertEqual(results["uniqueness_by_topic"], {"0": 0.95, "1": 0.95})

    def test_rejects_topics_with_fewer_than_five_unigrams(self):
        inputs = TopicMetricInputs(
            docs=["alpha beta gamma delta"],
            topic_words={
                "bertopic": {
                    "0": [
                        "alpha",
                        "beta",
                        "gamma",
                        "delta",
                        "alpha beta",
                    ]
                }
            },
            topic_labels={"bertopic": [0]},
        )

        with self.assertRaisesRegex(ValueError, "são necessários 5"):
            calculate_topic_metrics(inputs)

    def test_rejects_unigrams_missing_from_corpus(self):
        inputs = TopicMetricInputs(
            docs=["alpha beta gamma delta"],
            topic_words={
                "bertopic": {
                    "0": ["alpha", "beta", "gamma", "delta", "epsilon"]
                }
            },
            topic_labels={"bertopic": [0]},
        )

        with self.assertRaisesRegex(ValueError, "ausentes no corpus normalizado"):
            calculate_topic_metrics(inputs)

    def test_saves_aggregate_and_per_topic_csv(self):
        output_dir = self.data_dir / "results"
        results = {
            "topic_diversity": 0.75,
            "mean_topic_uniqueness": 0.75,
            "mean_npmi": 0.5,
            "mean_tfidf_coherence": -1.0,
            "documents_used_for_coherence": 2,
            "documents_without_tokens_excluded_from_coherence": 0,
            "uniqueness_by_topic": {"0": 0.75, "1": 0.75},
            "npmi_by_topic": {"0": 0.4, "1": 0.6},
            "tfidf_coherence_by_topic": {"0": -0.5, "1": -1.5},
            "unigram_term_count_by_topic": {"0": 5, "1": 5},
        }

        save_topic_metrics(results, output_dir)

        self.assertTrue((output_dir / "metrics.csv").is_file())
        self.assertTrue((output_dir / "metrics_by_topic.csv").is_file())


if __name__ == "__main__":
    unittest.main()
