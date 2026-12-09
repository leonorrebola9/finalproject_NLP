# Marcador de Sentimentos para Comentários do Reddit

Aplicação que usa **modelo de Linguagem em Larga Escala (LLMs)** para classificar o sentimento de comentários do Reddit e marcá-los com o seguinte esquema de cores:

🔴 **Negativo** · 🟢 **Positivo** · 🟡 **Ambíguo** · ⚪ **Neutro**

O sistema não é treinado: os LLMs recebem apenas um *prompt*. **Tudo corre localmente**, no próprio computador, através do [Ollama](https://ollama.com), sem APIs externas. A qualidade foi medida no dataset **GoEmotions** (Google), comparando três modelos e quatro estratégias de *prompting*.


![Aplicação](figures/app_preview.png)

---

## Funcionalidades

- **Modelo:** Mistral 7B (Mistral AI), o LLM local com melhores resultados na avaliação, executado com o Ollama.
- **Dois modos:** um comentário por linha, ou texto corrido dividido automaticamente em frases.
- **Comentários do conjunto de teste:** permite escolher um comentário do GoEmotions e comparar a resposta do modelo com o sentimento verdadeiro.
- Aceita qualquer comentário escrito pelo utilizador. A avaliação foi feita em inglês.

## Resultados principais

Avaliação final no conjunto de teste (600 comentários, 150 por sentimento), com o *prompt* few-shot:

| Modelo | Accuracy | F1 macro |
|---|---|---|
| **Mistral 7B** | **54,2%** | **0,51** |
| Gemma 3 4B | 50,8% | 0,47 |
| Llama 3.1 8B | 49,5% | 0,47 |

Na validação, explicar o significado de cada categoria no *prompt* foi o que mais melhorou os resultados. Exemplos (few-shot) e raciocínio passo a passo (chain-of-thought) não trouxeram ganhos significativos. Os resultados completos estão em `results/summary.csv` e na pasta `figures/`.

## Estrutura do projeto

```
├── .streamlit/config.toml      # tema da aplicação
├── app.py                      # aplicação (Streamlit)
├── requirements.txt            # bibliotecas necessárias
├── data/                       # dados do GoEmotions e amostras (validação e teste)
├── figures/                    # gráficos e matrizes de confusão
├── results/                    # respostas de cada modelo (CSV)
│   ├── llama/                  
│   ├── mistral/
│   ├── gemma/
│   └── summary.csv             # tabela-resumo de todas as experiências
└── src/
    ├── load_dataset.py         # 1. descarrega o GoEmotions
    ├── explore_dataset.py      # 2. exploração do dataset
    ├── make_sample.py          # 3. cria as amostras equilibradas
    ├── llama/                  # 4. experiências com o Llama 3.1 8B
    ├── mistral/                # 4. experiências com o Mistral 7B
    ├── gemma/                  # 4. experiências com o Gemma 3 4B
    └── compare_results.py      # 5. tabelas e figuras
```

## Instalação

Requer **Python 3.10+**.

1. Instalar as dependências:
   ```bash
   pip install -r requirements.txt
   ```

2. Instalar o [Ollama](https://ollama.com) e descarregar os modelos:
   ```bash
   ollama pull llama3.1:8b
   ollama pull mistral:7b
   ollama pull gemma3:4b
   ```

## Utilização

**Aplicação** (a partir da raiz do projeto):
```bash
streamlit run app.py
```

**Reproduzir as experiências**, pela ordem:
```bash
python src/load_dataset.py
python src/explore_dataset.py
python src/make_sample.py
python src/llama/run_all.py
python src/mistral/run_all.py
python src/gemma/run_all.py
python src/compare_results.py
```

Cada pasta de modelo tem os 4 *prompts* (`zero_shot.py`, `definitions.py`, `few_shot.py`, `chain_of_thought.py`, avaliados na validação) e a avaliação final (`few_shot_test.py`, no conjunto de teste). O `run_all.py` corre-os todos por ordem; também se podem correr um a um. Os resultados de cada modelo ficam em `results/<modelo>/`.

## Dados

[GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) (Demszky et al., 2020): cerca de 58 mil comentários do Reddit anotados com 27 emoções + neutral. As emoções foram agrupadas em quatro sentimentos com o mapeamento oficial dos autores. Os comentários com emoções de sentimentos diferentes ("mistos") foram excluídos da avaliação.

> Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G., & Ravi, S. (2020). *GoEmotions: A Dataset of Fine-Grained Emotions*. ACL 2020.

## Autora

Leonor Rebola, n.º 53663 \
GitHub: [@leonorrebola9](https://github.com/leonorrebola9)

Trabalho final da Unidade Curricular de **Processamento de Linguagem Natural** da Licenciatura em Inteligência Artificial e Ciência de Dados. \
Universidade da Beira Interior, 2026.