# Marcador de Sentimentos para Comentários do Reddit

Aplicação que usa **Modelos de Linguagem em Larga Escala (LLMs)** para classificar o sentimento de comentários do Reddit e marcá-los com o seguinte esquema de cores:

🔴 **Negativo** · 🟢 **Positivo** · 🟡 **Ambíguo** · ⚪ **Neutro**

Os LLMs recebem apenas um *prompt*, sendo que a qualidade foi medida no dataset **GoEmotions** (Google), comparando dois modelos e quatro estratégias de *prompting*.


![Aplicação](figures/app_preview.png)

---

## Funcionalidades

- **Dois LLMs à escolha:** Gemini 3.5 flash-lite (online, via API) ou Llama 3.1 8B (local, via Ollama).
- **Dois modos:** um comentário por linha, ou texto corrido dividido automaticamente em frases.
- **Comentários do conjunto de teste:** permite escolher um comentário do GoEmotions e comparar a resposta do modelo com o sentimento verdadeiro (✅/❌).
- Aceita qualquer comentário escrito pelo utilizador. A avaliação foi feita em inglês.

## Resultados principais

Avaliação final no conjunto de teste (240 comentários, 60 por sentimento), com o *prompt* few-shot:

| Modelo | Accuracy | F1 macro |
|---|---|---|
| **Gemini 3.5 flash-lite** | **59,6%** | **0,59** |
| Llama 3.1 8B (Ollama) | 48,3% | 0,46 |

Na validação, explicar o significado de cada categoria no *prompt* foi o que mais melhorou os resultados (+13 pontos). Exemplos (few-shot) e raciocínio passo a passo (chain-of-thought) não trouxeram ganhos significativos. Os resultados completos estão em `results/summary.csv` e na pasta `figures/`.

## Estrutura do projeto

```
├── .streamlit/config.toml      # tema da aplicação
├── app.py                      # aplicação (Streamlit)
├── requirements.txt            # bibliotecas necessárias
├── data/                       # dados do GoEmotions e amostras (validação e teste)
├── figures/                    # gráficos e matrizes de confusão
├── results/
│   ├── gemini/                 # respostas do Gemini (CSV)
│   ├── ollama/                 # respostas do Llama (CSV)
│   └── summary.csv             # tabela-resumo de todas as experiências
└── src/
    ├── load_dataset.py         # 1. descarrega o GoEmotions
    ├── explore_dataset.py      # 2. exploração do dataset
    ├── make_sample.py          # 3. cria as amostras equilibradas
    ├── gemini/                 # 4. experiências com o Gemini (4 prompts)
    ├── ollama/                 # 4. experiências com o Llama (4 prompts)
    ├── final_evaluation/       # 5. avaliação final no conjunto de teste
    └── compare_results.py      # 6. tabelas e figuras
```

## Instalação

Requer **Python 3.10+**.

1. Instalar as dependências:
   ```bash
   pip install -r requirements.txt
   ```

2. **Gemini:** criar uma chave em [Google AI Studio](https://aistudio.google.com) e guardá-la num ficheiro `.env` na raiz do projeto:
   ```
   GEMINI_API_KEY=a_tua_chave
   ```

3. **Llama (opcional):** instalar o [Ollama](https://ollama.com) e descarregar o modelo:
   ```bash
   ollama pull llama3.1:8b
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
python src/gemini/zero_shot.py          # e definitions.py, few_shot.py, chain_of_thought.py
python src/ollama/zero_shot.py          # idem
python src/final_evaluation/gemini_few_shot.py
python src/final_evaluation/ollama_few_shot.py
python src/compare_results.py
```

O plano gratuito do Gemini tem limites de pedidos por minuto e por dia. Os scripts fazem pausas automáticas entre pedidos.

## Dados

[GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) (Demszky et al., 2020): cerca de 58 mil comentários do Reddit anotados com 27 emoções + neutral. As emoções foram agrupadas em quatro sentimentos com o mapeamento oficial dos autores. Os comentários com emoções de sentimentos diferentes ("mistos") foram excluídos da avaliação.

> Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G., & Ravi, S. (2020). *GoEmotions: A Dataset of Fine-Grained Emotions*. ACL 2020.

## Autora

Leonor Rebola, nº 53663 \
GitHub: [@leonorrebola9](https://github.com/leonorrebola9)

Trabalho final da Unidade Curricular de **Processamento de Linguagem Natural** da **Licenciatura em Inteligência Artificial e Ciência de Dados**. \
Universidade da Beira Interior, 2026.