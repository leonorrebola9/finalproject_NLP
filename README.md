# Marcador de Sentimentos para Comentários de Redes Sociais

Aplicação que usa **Modelos de Linguagem de Larga Escala (LLMs)** para classificar o sentimento de comentários de redes sociais e marcá-los com o seguinte esquema de cores:

🔴 **Negativo** · 🟢 **Positivo** · 🟡 **Ambíguo** · ⚪ **Neutro**

Os LLMs recebem apenas um *prompt*, e **tudo corre localmente** através do [Ollama](https://ollama.com). \
A qualidade foi medida no dataset **GoEmotions** (Google), comparando três modelos e quatro estratégias de *prompting*. A aplicação analisa comentários de vídeos do **YouTube** e agrupa-os por temas.

![Aplicação](figures/app_preview.png)

---

## Funcionalidades

- **Modelo:** Mistral 7B (Mistral AI), o LLM com melhores resultados na avaliação, com o *prompt* *chain-of-thought*.
- **Raciocínio visível:** em cada comentário, o botão "Porquê?" mostra a explicação do modelo.
- **Três modos:**
  - **Vídeo do YouTube:** a partir do *link* de um vídeo, recolhe os comentários mais relevantes (até 200) através da YouTube Data API;
  - **Comentários escritos:** um comentário por linha;
  - **Texto corrido:** dividido automaticamente em frases.
- **Temas:** os comentários de um vídeo são agrupados por temas (*embeddings* bge-m3 + K-Means), com um nome sugerido pelo Mistral, o sentimento de cada tema e a qualidade do agrupamento (*silhouette*).
- **Gráficos:** número de comentários e de *likes* por sentimento.
- A avaliação foi feita com comentários em inglês, pelo que a aplicação funciona melhor nessa língua.

![Comentários classificados](figures/app_comentarios.png)

## Resultados principais

Avaliação final no conjunto de teste do GoEmotions (600 comentários, 150 por sentimento), com o *prompt* *chain-of-thought*:

| Modelo | Accuracy | F1 macro |
|---|---|---|
| **Mistral 7B** | **57,8%** | **0,57** |
| Gemma 3 4B | 55,5% | 0,54 |
| Llama 3.1 8B | 52,2% | 0,50 |
| *Naive Bayes (treinado, referência)* | *55,8%* | *0,55* |

Na validação, o *chain-of-thought* obteve a melhor *accuracy* nos três modelos e melhorou sobretudo a classe neutra. Os LLMs, sem treino, ficaram próximos de um classificador simples treinado com cerca de 40 mil comentários.

**No YouTube**, com 140 comentários anotados à mão, o Mistral obteve 52,1% de *accuracy* e F1 macro de 0,45, acertando bem os positivos e falhando quase todos os ambíguos.

Os resultados completos estão em `results/summary.csv` e na pasta `figures/`; o relatório está em `report/`.

## Estrutura do projeto

```
├── .streamlit/config.toml      # tema da aplicação
├── app.py                      # aplicação (Streamlit)
├── requirements.txt            # bibliotecas necessárias
├── data/
│   ├── goemotions/             # GoEmotions (treino, validação e teste)
│   ├── samples/                # amostras avaliadas (validação, teste e YouTube)
│   └── youtube/                # comentários do YouTube anotados à mão (Excel)
├── figures/                    # gráficos, matrizes de confusão e imagens da aplicação
├── report/                     # relatório (PDF)
├── results/                    # respostas de cada LLM (CSV)
│   ├── llama/                  # validation/ e test/
│   ├── mistral/                # validation/, test/ e youtube/
│   ├── gemma/
│   └── summary.csv             # tabela-resumo das experiências no GoEmotions
├── results_baseline/           # respostas do Naive Bayes
└── src/
    ├── load_dataset.py         # 1. descarrega o GoEmotions
    ├── explore_dataset.py      # 2. exploração do dataset
    ├── make_sample.py          # 3. cria as amostras equilibradas
    ├── llm_scripts/            # 4. experiências com os LLMs
    │   ├── prompts.py          #    os 4 prompts (iguais para todos os modelos)
    │   ├── evaluation.py       #    código comum (classificar, guardar, mostrar resultados)
    │   ├── llama.py
    │   ├── mistral.py
    │   ├── gemma.py
    │   └── youtube_eval.py     #    avaliação nos comentários do YouTube
    ├── baseline.py             # 5. modelo de referência (Naive Bayes)
    ├── compare_results.py      # 6. tabelas e figuras
    ├── youtube/
    │   ├── youtube_api.py      # recolha de comentários do YouTube
    │   └── collect_sample.py   # amostra do YouTube para anotar à mão
    └── topics/topics.py        # agrupamento por temas (aplicação)
```

## Instalação

Requer **Python 3.10+**.

1. Instalar as dependências:
   ```bash
   pip install -r requirements.txt
   ```

2. Instalar o [Ollama](https://ollama.com) e descarregar os modelos:
   ```bash
   ollama pull mistral:7b      # aplicação e avaliação
   ollama pull bge-m3          # temas da aplicação
   ollama pull llama3.1:8b     # só para a avaliação
   ollama pull gemma3:4b       # só para a avaliação
   ```

3. Para o modo **Vídeo do YouTube**, criar uma chave da [YouTube Data API v3](https://developers.google.com/youtube/v3) e guardá-la num ficheiro `.env` na raiz do projeto:
   ```
   YOUTUBE_API_KEY=a_tua_chave
   ```
   O ficheiro `.env` não é partilhado. Os outros modos funcionam sem chave.

## Utilização

**Aplicação** (a partir da raiz do projeto):
```bash
python -m streamlit run app.py
```

**Reproduzir as experiências**, pela ordem:
```bash
python src/load_dataset.py
python src/explore_dataset.py
python src/make_sample.py
python src/llm_scripts/llama.py          # 4 prompts na validação
python src/llm_scripts/mistral.py
python src/llm_scripts/gemma.py
python src/llm_scripts/llama.py test     # melhor prompt no teste (uma única vez)
python src/llm_scripts/mistral.py test
python src/llm_scripts/gemma.py test
python src/baseline.py
python src/compare_results.py
```

**Avaliação no YouTube:**
```bash
python src/youtube/collect_sample.py     # cria data/youtube/youtube_sample.xlsx (coluna "label" vazia)
# anotar à mão a coluna "label": positive, negative, ambiguous, neutral (ou mixed)
python src/llm_scripts/youtube_eval.py   # classifica com o Mistral e mostra os resultados
```

Os resultados de cada modelo ficam em `results/<modelo>/validation/`, `results/<modelo>/test/` e, no caso do Mistral, `results/mistral/youtube/`.

## Dados

[GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) (Demszky et al., 2020): cerca de 58 mil comentários do Reddit anotados com 27 emoções + neutral. As emoções foram agrupadas em quatro sentimentos com o mapeamento oficial dos autores. Os comentários com emoções de sentimentos diferentes ("mistos") foram excluídos da avaliação.

A aplicação deveria recolher comentários do Reddit, mas a criação de novas aplicações na API do Reddit exige aprovação manual, pelo que se utilizou a API do YouTube. Para medir o desempenho nesta plataforma, 140 comentários de três vídeos em inglês foram anotados à mão, sem conhecer as respostas do modelo.

## Autora

Leonor Rebola, n.º 53663 \
GitHub: [@leonorrebola9](https://github.com/leonorrebola9)

Trabalho final da Unidade Curricular de **Processamento de Linguagem Natural** da Licenciatura em Inteligência Artificial e Ciência de Dados. \
Universidade da Beira Interior, 2026.