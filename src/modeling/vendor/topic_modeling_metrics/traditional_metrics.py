# Vendored from antonio258/topic_modeling_metrics at c09db2acd292af79de8bf6668f7cdf018b6826a3.
# Copyright (c) 2024 Antônio Pereira; see LICENSE in this directory.
import math
import logging
import urllib.parse
import numpy as np
import requests

from collections import Counter

from gensim.models.keyedvectors import KeyedVectors
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.spatial import distance

from scipy.sparse import csr_matrix
from .utils import Logger

PALMETTO_METRICS = {"cv", "cp", "ca", "npmi", "uci", "umass"}


class TraditionalMetrics:
    def __init__(self, docs: list, topic_words: dict, n_words=None):
        self.docs = docs
        self.topic_words = topic_words
        self.logger = Logger("traditional_metrics").get_logger()
        self.n_words = n_words
        if not n_words:
            self.n_words = len(topic_words[list(topic_words.keys())[0]])
        else:
            for topic in self.topic_words:
                self.topic_words[topic] = self.topic_words[topic][:n_words]

        self.embedding = None

    @staticmethod
    def _get_coocorrency(word_index1: int, word_index2: int, X: csr_matrix):
        count_word1 = X[:, word_index1].toarray()
        count_word2 = X[:, word_index2].toarray()

        count_concat = np.concatenate((count_word1, count_word2), axis=1)
        count_min = np.min(count_concat, axis=1)
        return count_min.sum()

    def _npmi(self, X: csr_matrix, vocab: np.ndarray, word_index1: int, word_index2: int):
        try:
            pmi = math.log(
                (self._get_coocorrency(word_index1, word_index2, X) / X.sum())
                / (
                    (X.getcol(word_index1).sum() / X.sum())
                    * (X.getcol(word_index2).sum() / X.sum())
                )
            )
        except ValueError:
            pmi = 0

        try:
            npmi = pmi / (
                -1 * math.log(self._get_coocorrency(word_index1, word_index2, X) / X.sum())
            )
        except ValueError:
            npmi = 0
        return npmi

    def get_npmi(self):
        vectorizer = CountVectorizer(tokenizer=lambda x: x.split(" "), token_pattern=None)
        X = vectorizer.fit_transform(self.docs)
        vocab = vectorizer.get_feature_names_out()

        topics_npmi = {}
        for topic_number, topic in self.topic_words.items():
            topics_results = []
            for i in range(len(topic)):
                for j in range(i + 1, len(topic)):
                    try:
                        word_index1 = np.where(vocab == topic[i])[0][0]
                        word_index2 = np.where(vocab == topic[j])[0][0]
                    except Exception as error:
                        print(repr(topic[i]), repr(topic[j]))
                        raise error
                    topics_results.append(self._npmi(X, vocab, word_index1, word_index2))
            topics_npmi[topic_number] = np.mean(topics_results)

        return topics_npmi

    def _count_tf_idf_repr(self):
        vectorizer = TfidfVectorizer(
            encoding="utf-8",
            analyzer="word",
            use_idf=True,
            smooth_idf=False,
            stop_words=None,
            tokenizer=lambda x: x.split(" "),
            token_pattern=None,
        )
        X = vectorizer.fit_transform(self.docs)
        tf_idf_t = csr_matrix(X).transpose()

        words = vectorizer.get_feature_names_out()
        frequency = {}
        docs = {}
        for topic in self.topic_words.values():
            for word in topic:
                word_index = np.where(words == word)[0]
                frequency[word] = float(tf_idf_t[word_index].data.shape[0])
                docs[word] = set(tf_idf_t[word_index].nonzero()[1])

        return frequency, docs

    def get_tfidf_coherence(self):
        word_frequency, term_docs = self._count_tf_idf_repr()
        coherence = {}

        for topic_id, top_words in self.topic_words.items():
            coherence_topic = 0.0
            for i in range(1, len(top_words)):
                for j in range(0, i):
                    word_frequency_i = word_frequency[top_words[j]]
                    cooccurrence = float(
                        len(term_docs[top_words[j]].intersection(term_docs[top_words[i]]))
                    )
                    coherence_topic += np.log((cooccurrence + 1.0) / word_frequency_i)

            coherence[topic_id] = coherence_topic

        return coherence

    def _get_palmetto_metric(self, words: list, base_url: str, metric: str):
        encoded_words = urllib.parse.quote(" ".join(words))
        url = f"{base_url}/service/{metric}?words={encoded_words}"

        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            return float(response.text.strip())
        except requests.RequestException as error:
            self.logger.warning(f"Erro ao consultar o Palmetto: {error}. Retornando 0.0")
            return 0.0
        except ValueError as error:
            self.logger.warning(f"Erro ao converter resposta do Palmetto: {error}. Retornando 0.0")
            return 0.0

    def get_coherence(self, metric: str = "cv", base_url: str = "http://localhost:7777"):
        if metric not in PALMETTO_METRICS:
            raise ValueError(f"Metrica '{metric}' invalida. Use uma de: {sorted(PALMETTO_METRICS)}")

        coherence = {}
        for topic_number, topic in self.topic_words.items():
            coherence[topic_number] = (
                self._get_palmetto_metric(topic, base_url, metric) if topic else 0.0
            )

        self.logger.info(f"Coerencia {metric} calculada para {len(coherence)} topicos.")
        return coherence

    def get_topic_diversity(self):
        all_words = [word for topic in self.topic_words.values() for word in topic]
        if not all_words:
            return 0.0

        return len(set(all_words)) / len(all_words)

    def get_topic_uniqueness(self):
        word_topic_count = Counter(word for topic in self.topic_words.values() for word in set(topic))

        topic_uniqueness = {}
        for topic_number, topic in self.topic_words.items():
            uniqueness = [1 / word_topic_count[word] for word in topic]
            topic_uniqueness[topic_number] = np.mean(uniqueness) if uniqueness else 0.0

        return topic_uniqueness

    def _get_word_embedding(self, word):
        try:
            return self.embedding[word].tolist()
        except KeyError:
            return None

    def get_embedding_distance(self, embedding_path: str, binary_embedding=False):
        self.embedding = KeyedVectors.load_word2vec_format(
            embedding_path, binary=binary_embedding
        )
        topic_size = sum(len(self.topic_words[topic]) for topic in self.topic_words)
        embedding_topic_size = 0
        topic_embedding = []
        for topic in self.topic_words:
            embeddings = [self._get_word_embedding(word) for word in self.topic_words[topic]]
            embeddings = [embedding for embedding in embeddings if embedding]
            embedding_topic_size += len(embeddings)
            topic_embedding.append(embeddings[:])

        self.logger.info(f"{embedding_topic_size / topic_size} de palavras em tópicos mapeadas...")

        embedding_metric = {}
        for topic_number, topic in enumerate(topic_embedding):
            topic_results = []
            for i in range(len(topic)):
                for j in range(i + 1, len(topic)):
                    result = 1 - distance.cosine(topic[i], topic[j])
                    topic_results.append(result)
            embedding_metric[topic_number] = np.mean(topic_results)

        return embedding_metric
