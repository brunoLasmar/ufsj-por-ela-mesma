# UFSJ por ela mesma

Projeto para coletar notícias e boletins da Universidade Federal de São João del-Rei (UFSJ), preparar os textos, descobrir tópicos com BERTopic e explorar os resultados em um painel interativo.

O fluxo principal é:

```text
Site da UFSJ
└── 1. Coleta de notícias e boletins
    └── data/raw/
        └── 2. Limpeza e preparação
            └── data/clean/cleaned_*.json
                └── 3. Modelagem de tópicos com BERTopic
                    ├── Atribuições e representações dos tópicos
                    ├── Evolução temporal e árvore de tópicos
                    └── 4. Painel de visualização e avaliação
```

Os comandos abaixo devem ser executados a partir da raiz do repositório.

## Preparar o ambiente

O ambiente principal contém as dependências de coleta, preparação, modelagem e visualização:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

Os comandos chamam diretamente o Python do ambiente virtual, sem exigir ativação ou uma shell específica.

Na primeira execução da modelagem, o NLTK baixa a lista de stopwords em português e o Sentence Transformers pode baixar o modelo de embeddings. Portanto, é necessário acesso à internet nessa etapa. O uso de GPU é opcional.

As métricas tradicionais usam um ambiente separado, definido em [`requirements-metrics.txt`](requirements-metrics.txt):

```bash
python3 -m venv .venv-metrics
.venv-metrics/bin/python -m pip install --upgrade pip
.venv-metrics/bin/python -m pip install -r requirements-metrics.txt
```

## Executar o fluxo de dados

### 1. Coletar notícias e boletins

```bash
.venv/bin/python -m src.crawler.crawler
```

O crawler usa `requests` e Beautiful Soup para extrair notícias e boletins do site da UFSJ. A coleta é executada sob demanda, e os endereços e faixas podem ser ajustados em [`crawler.py`](src/crawler/crawler.py):

- `links_mais_noticias(1)` usa o padrão `https://ufsj.edu.br/noticias_ler.php?codigo_noticia={codigo}`. Altere os limites de `range(10369, 10745)` nessa função para mudar os códigos de notícias buscados.
- `links_boletins()` usa o padrão `https://ufsj.edu.br/ascom/boletim{codigo}.php`. Altere os limites de `range(1255, 1507)` nessa função para mudar os códigos de boletins buscados.

Em Python, o limite final de `range` não é incluído: os valores atuais percorrem os códigos de notícias `10369–10744` e os códigos de boletins `1255–1506`. Se a estrutura dos endereços do site mudar, atualize também os padrões de URL nessas funções. `links_mais_noticias(0)` é uma alternativa implementada que busca links nas páginas de listagem 1 a 12; o `main()` usa a busca pelo intervalo de códigos.

No último treinamento, os arquivos limpos continham 370 notícias publicadas de `2024-06-04` a `2025-06-30` e 1.489 itens de boletim publicados de `2022-12-08` a `2025-11-28` (1.859 documentos no total). Os códigos de origem correspondiam às faixas acima. As datas efetivas dos boletins são mais amplas que o período descrito no comentário do crawler; os códigos de boletim não correspondem diretamente a um intervalo de datas.

Saídas:

- `data/raw/noticias.json`
- `data/raw/boletins.json`

Se os arquivos brutos já estiverem disponíveis, esta etapa pode ser pulada.

### 2. Limpar e preparar os textos

```bash
.venv/bin/python -m src.data_prep.data_prep
```

O preparo remove registros incompletos, converte datas para um formato consistente, limpa prefixos numéricos dos títulos e normaliza espaços.

Saídas:

- `data/clean/cleaned_noticias.json`
- `data/clean/cleaned_boletins.json`

### 3. Treinar o modelo de tópicos

```bash
.venv/bin/python -m src.modeling.modelagem_topicos
```

O script unifica notícias e boletins e treina o BERTopic com o modelo de embeddings `paraphrase-multilingual-mpnet-base-v2`. O pipeline usa as etapas internas do BERTopic para gerar embeddings, reduzir dimensionalidade, agrupar documentos e representar tópicos com c-TF-IDF.

Configurações relevantes em [`modelagem_topicos.py`](src/modeling/modelagem_topicos.py):

| Configuração | Valor | Função |
|---|---:|---|
| Modelo de embeddings | `paraphrase-multilingual-mpnet-base-v2` | Representa semanticamente os textos em português e outros idiomas |
| `min_cluster_size` | `10` | Tamanho mínimo de um grupo identificado pelo HDBSCAN |
| `min_samples` | `3` | Controla a exigência de densidade do HDBSCAN |
| `nr_topics` | `"auto"` | Permite ao BERTopic reduzir tópicos semelhantes |
| `ngram_range` | `(1, 2)` | Permite palavras e expressões de duas palavras na representação dos tópicos |

O rótulo `-1` representa documentos que o HDBSCAN não atribuiu a um tópico. Ele é tratado como ruído, não como um tópico temático comum.

Arquivos gerados em `data/clean/`:

| Arquivo | Conteúdo |
|---|---|
| `info_topicos.json` | Resumo dos tópicos, frequências e termos representativos |
| `info_documentos.json` | Texto e tópico atribuído a cada documento |
| `topicos_tempo.json` | Frequência dos tópicos ao longo do tempo |
| `arvore_topicos.txt` | Hierarquia de tópicos calculada pelo BERTopic |
| `modelo_topicos_ufsj/` | Modelo salvo e representações dos tópicos |

### 4. Visualizar os resultados

```bash
.venv/bin/python src/visualization/app.py
```

Abra [http://127.0.0.1:8050](http://127.0.0.1:8050) no navegador. O painel apresenta indicadores gerais, frequência dos tópicos, evolução temporal e ferramentas para explorar as representações dos tópicos. Ele lê os arquivos produzidos pela modelagem em `data/clean/`.

## Avaliar os tópicos

As avaliações comparam propriedades diferentes dos resultados e não produzem, por si só, um veredito sobre a qualidade semântica dos tópicos. A interpretação também depende de inspecionar os textos associados a cada tópico.

Parte da implementação de avaliação foi incorporada ou adaptada do projeto [`topic_modeling_metrics`](https://github.com/antonio258/topic_modeling_metrics), de Antônio Pereira, licenciado sob MIT. O módulo tradicional incluído está em [`traditional_metrics.py`](src/modeling/vendor/topic_modeling_metrics/traditional_metrics.py); as métricas de agrupamento adaptadas estão em [`cluster_metrics.py`](src/modeling/vendor/topic_modeling_metrics/cluster_metrics.py). A atribuição e a licença estão em [`src/modeling/vendor/topic_modeling_metrics/LICENSE`](src/modeling/vendor/topic_modeling_metrics/LICENSE). Este repositório executa apenas as métricas descritas abaixo; métodos opcionais do projeto original, como coerência via Palmetto e similaridade de embeddings de palavras, não são executados pelo fluxo atual.

### Métricas tradicionais

Execute no ambiente `.venv-metrics`:

```bash
.venv-metrics/bin/python -m src.modeling.avaliacao_topicos
```

O script verifica o alinhamento entre textos, atribuições e representações do modelo, e calcula:

- **Diversidade de tópicos**: proporção de termos distintos entre os termos mais relevantes;
- **Exclusividade**: quanto os termos de cada tópico são exclusivos em relação aos demais;
- **NPMI**: coocorrência dos termos representativos no corpus;
- **Coerência TF-IDF**: coocorrência dos termos na representação TF-IDF.

Diversidade e exclusividade usam até 10 termos por tópico. NPMI e coerência TF-IDF usam os cinco primeiros unigramas; bigramas não entram nesses dois cálculos. Textos sem palavras válidas são excluídos apenas das métricas de coerência.

### Métricas de agrupamento

Execute no ambiente principal, que contém Sentence Transformers:

```bash
.venv/bin/python -m src.modeling.metricas_agrupamento
```

O script gera novamente os embeddings dos documentos com `paraphrase-multilingual-mpnet-base-v2` e calcula:

- **Silhouette**: separação e coesão dos grupos, globalmente e por tópico;
- **Calinski–Harabasz**: relação entre dispersão entre grupos e dentro dos grupos;
- **BetaCV**: relação entre distâncias médias dentro dos grupos e entre grupos.

As métricas globais são calculadas em dois cenários: incluindo e excluindo documentos rotulados como `-1`. Os embeddings são calculados no espaço original do modelo de sentenças, não no espaço reduzido pelo UMAP.

Os quatro arquivos de avaliação são salvos em `data/clean/avaliacao_topicos/`:

| Arquivo | Conteúdo |
|---|---|
| `metrics.csv` | Resumo das métricas tradicionais |
| `metrics_by_topic.csv` | Métricas tradicionais por tópico |
| `cluster_metrics.csv` | Métricas de agrupamento, com e sem `-1` |
| `cluster_silhouette_by_topic.csv` | Silhouette e fração negativa por tópico |

Os scripts aceitam `--data-dir` e `--output-dir`; o de agrupamento também aceita `--embedding-model`. Use `--help` para ver as opções.

## Testes

Os testes usam dados sintéticos e verificam validações de entrada, cálculos, tratamento do ruído e criação dos CSVs. Eles não treinam o BERTopic nem avaliam a qualidade semântica do modelo.

```bash
.venv-metrics/bin/python -m unittest discover -s tests -p 'test_avaliacao_topicos.py'
.venv/bin/python -m unittest discover -s tests -p 'test_metricas_agrupamento.py'
```

## Estrutura do repositório

```text
src/
├── crawler/       # coleta de notícias e boletins
├── data_prep/     # limpeza e preparação dos dados
├── modeling/      # BERTopic e avaliação dos tópicos
└── visualization/ # painel Dash e gráficos Plotly
data/
├── raw/           # dados extraídos do site da UFSJ
└── clean/         # dados preparados e saídas da modelagem
tests/             # testes automatizados
```
