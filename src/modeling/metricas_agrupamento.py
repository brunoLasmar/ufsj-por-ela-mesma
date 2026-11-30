import argparse
import csv
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np

from src.modeling.avaliacao_topicos import (
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    load_topic_metric_inputs,
)
from src.modeling.vendor.topic_modeling_metrics.cluster_metrics import ClusterMetrics


DEFAULT_EMBEDDING_MODEL = "paraphrase-multilingual-mpnet-base-v2"


def embed_documents(docs: list[str], model_name: str = DEFAULT_EMBEDDING_MODEL) -> np.ndarray:
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    return model.encode(
        docs,
        batch_size=8,
        convert_to_numpy=True,
        show_progress_bar=True,
    )


def calculate_cluster_metrics(
    embeddings: np.ndarray, labels: list[int] | np.ndarray
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    embeddings = np.asarray(embeddings)
    labels = np.asarray(labels)
    if len(embeddings) != len(labels):
        raise ValueError("A quantidade de embeddings deve corresponder aos rótulos.")

    global_results = []
    topic_results = []
    for include_noise in (True, False):
        mask = np.ones(len(labels), dtype=bool) if include_noise else labels != -1
        scenario_labels = labels[mask]
        scenario_embeddings = embeddings[mask]
        scenario = "including_noise" if include_noise else "excluding_noise"

        metrics = ClusterMetrics(scenario_embeddings, scenario_labels)
        silhouette_values = metrics.silhouette_by_document()
        global_results.append(
            {
                "scenario": scenario,
                "document_count": len(scenario_labels),
                "cluster_count": len(np.unique(scenario_labels)),
                "silhouette": float(silhouette_values.mean()),
                "calinski_harabasz": metrics.calinski(),
                "beta_cv": metrics.beta_cv(),
            }
        )

        for topic_id in np.unique(scenario_labels):
            values = silhouette_values[scenario_labels == topic_id]
            topic_results.append(
                {
                    "scenario": scenario,
                    "topic_id": int(topic_id),
                    "document_count": len(values),
                    "mean_silhouette": mean(values),
                    "median_silhouette": median(values),
                    "negative_silhouette_fraction": float(np.mean(values < 0)),
                }
            )

    return global_results, topic_results


def save_cluster_metrics(
    global_results: list[dict[str, Any]],
    topic_results: list[dict[str, Any]],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "cluster_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(global_results[0]))
        writer.writeheader()
        writer.writerows(global_results)

    with (output_dir / "cluster_silhouette_by_topic.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(topic_results[0]))
        writer.writeheader()
        writer.writerows(topic_results)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calcula métricas de agrupamento dos tópicos BERTopic."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    args = parser.parse_args()

    inputs = load_topic_metric_inputs(args.data_dir)
    embeddings = embed_documents(inputs.docs, args.embedding_model)
    global_results, topic_results = calculate_cluster_metrics(
        embeddings, inputs.topic_labels["bertopic"]
    )
    save_cluster_metrics(global_results, topic_results, args.output_dir)

    for result in global_results:
        print(
            f"{result['scenario']}: silhouette={result['silhouette']:.4f}, "
            f"calinski_harabasz={result['calinski_harabasz']:.4f}, "
            f"beta_cv={result['beta_cv']:.4f}"
        )
    for topic_result in topic_results:
        if topic_result["topic_id"] in (16, 22):
            print(
                f"tópico {topic_result['topic_id']} ({topic_result['scenario']}): "
                f"silhouette média={topic_result['mean_silhouette']:.4f}, "
                f"documentos={topic_result['document_count']}, "
                f"fração negativa={topic_result['negative_silhouette_fraction']:.1%}"
            )
    print(f"CSV salvos em: {args.output_dir}")


if __name__ == "__main__":
    main()
