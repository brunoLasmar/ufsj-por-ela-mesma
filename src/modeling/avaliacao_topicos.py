import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "clean"
DEFAULT_OUTPUT_DIR = DEFAULT_DATA_DIR / "avaliacao_topicos"


@dataclass
class TopicMetricInputs:
    docs: list[str]
    topic_words: dict[str, dict[str, list[str]]]
    topic_labels: dict[str, list[int]]


def _read_json_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        rows = json.load(file)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Esperava uma lista de objetos JSON em {path}.")
    return rows


def load_topic_metric_inputs(data_dir: Path = DEFAULT_DATA_DIR) -> TopicMetricInputs:
    data_dir = Path(data_dir)
    doc_rows = []
    for filename in ("cleaned_noticias.json", "cleaned_boletins.json"):
        doc_rows.extend(_read_json_rows(data_dir / filename))

    docs = []
    for index, row in enumerate(doc_rows):
        text = row.get("texto")
        if not isinstance(text, str):
            raise ValueError(f"Texto ausente ou inválido na linha {index} dos dados de entrada.")
        docs.append(text)

    assignments = _read_json_rows(data_dir / "info_documentos.json")
    if len(assignments) != len(docs):
        raise ValueError(
            f"Quantidade de atribuições ({len(assignments)}) diferente dos textos ({len(docs)})."
        )

    labels = []
    for index, (text, assignment) in enumerate(zip(docs, assignments)):
        if assignment.get("Document") != text:
            raise ValueError(f"Atribuição de tópico desalinhada com o texto na linha {index}.")
        label = assignment.get("Topic")
        if isinstance(label, bool) or not isinstance(label, int):
            raise ValueError(f"Rótulo de tópico inválido na linha {index}: {label!r}.")
        labels.append(label)

    with (data_dir / "modelo_topicos_ufsj" / "topics.json").open(encoding="utf-8") as file:
        model_topics = json.load(file)
    representations = model_topics.get("topic_representations")
    if not isinstance(representations, dict):
        raise ValueError("O arquivo do modelo não contém `topic_representations` válido.")

    words_by_topic = {}
    for topic_id, pairs in representations.items():
        topic_id = str(topic_id)
        if topic_id == "-1":
            continue
        if not isinstance(pairs, list):
            raise ValueError(f"Representação inválida para o tópico {topic_id}.")

        words = []
        for pair in pairs:
            if (
                not isinstance(pair, list)
                or len(pair) < 2
                or not isinstance(pair[0], str)
                or not pair[0].strip()
            ):
                raise ValueError(f"Palavra inválida na representação do tópico {topic_id}.")
            words.append(pair[0])
        if not words:
            raise ValueError(f"O tópico {topic_id} não tem palavras representativas.")
        words_by_topic[topic_id] = words

    assigned_topics = {str(label) for label in labels if label != -1}
    missing_topics = assigned_topics - words_by_topic.keys()
    if missing_topics:
        raise ValueError(
            f"Faltam representações para tópicos atribuídos: {', '.join(sorted(missing_topics))}."
        )

    return TopicMetricInputs(
        docs=docs,
        topic_words={"bertopic": words_by_topic},
        topic_labels={"bertopic": labels},
    )


def calculate_topic_metrics(inputs: TopicMetricInputs) -> dict[str, Any]:
    from src.modeling.vendor.topic_modeling_metrics.traditional_metrics import TraditionalMetrics

    method_words = {
        topic_id: words.copy()
        for topic_id, words in inputs.topic_words["bertopic"].items()
    }
    metrics = TraditionalMetrics(
        docs=inputs.docs,
        topic_words=method_words,
        n_words=10,
    )
    uniqueness = metrics.get_topic_uniqueness()

    return {
        "topic_diversity": metrics.get_topic_diversity(),
        "mean_topic_uniqueness": mean(uniqueness.values()) if uniqueness else 0.0,
        "uniqueness_by_topic": uniqueness,
    }


def save_topic_metrics(results: dict[str, Any], output_dir: Path = DEFAULT_OUTPUT_DIR) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "method",
                "topic_count",
                "topic_diversity",
                "mean_topic_uniqueness",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "method": "bertopic",
                "topic_count": len(results["uniqueness_by_topic"]),
                "topic_diversity": results["topic_diversity"],
                "mean_topic_uniqueness": results["mean_topic_uniqueness"],
            }
        )

    with (output_dir / "metrics_by_topic.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=["method", "topic_id", "uniqueness"])
        writer.writeheader()
        for topic_id, uniqueness in results["uniqueness_by_topic"].items():
            writer.writerow(
                {"method": "bertopic", "topic_id": topic_id, "uniqueness": uniqueness}
            )


def _print_input_summary(inputs: TopicMetricInputs) -> None:
    topic_words = inputs.topic_words["bertopic"]
    labels = inputs.topic_labels["bertopic"]
    terms = [word for words in topic_words.values() for word in words]

    print(f"Documentos carregados e alinhados: {len(inputs.docs)}")
    print(f"Tópicos com palavras (excluindo -1): {len(topic_words)}")
    print(f"Documentos atribuídos a -1: {sum(label == -1 for label in labels)}")
    print(f"Textos vazios mantidos: {sum(not text.strip() for text in inputs.docs)}")
    print(f"Termos com espaços (por exemplo, bigramas): {sum(' ' in word for word in terms)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Calcula métricas tradicionais dos tópicos BERTopic.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    inputs = load_topic_metric_inputs(args.data_dir)
    _print_input_summary(inputs)
    if args.validate_only:
        return

    results = calculate_topic_metrics(inputs)
    save_topic_metrics(results, args.output_dir)
    print(f"Diversidade: {results['topic_diversity']:.4f}")
    print(f"Exclusividade média: {results['mean_topic_uniqueness']:.4f}")
    print(f"CSV salvos em: {args.output_dir}")


if __name__ == "__main__":
    main()
