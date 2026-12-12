'''
llama.py

All the experiments with Llama 3.1 8B (Meta), run locally with Ollama (llama3.1:8b).

    python src/llama.py         -> the 4 prompts on the VALIDATION sample (200 comments)
    python src/llama.py test    -> the best prompt on the TEST sample (600 comments), run only once

Results go to results/llama/. The prompts are in prompts.py and the shared code in evaluation.py.
'''

import sys
from evaluation import run, STRATEGIES

MODEL = "llama3.1:8b"
FOLDER = "llama"

# Best prompt on the validation sample (chosen before running the test)
BEST_PROMPT = "chain_of_thought"

if len(sys.argv) > 1 and sys.argv[1] == "test":
    run(MODEL, FOLDER, BEST_PROMPT, "test")
else:
    for strategy in STRATEGIES:
        run(MODEL, FOLDER, strategy, "validation")
