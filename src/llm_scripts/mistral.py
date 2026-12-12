'''
mistral.py

All the experiments with Mistral 7B (Mistral AI), run locally with Ollama (mistral:7b).

    python src/mistral.py         -> the 4 prompts on the VALIDATION sample (200 comments)
    python src/mistral.py test    -> the best prompt on the TEST sample (600 comments), run only once

Results go to results/mistral/. The prompts are in prompts.py and the shared code in evaluation.py.
'''

import sys
from evaluation import run, STRATEGIES

MODEL = "mistral:7b"
FOLDER = "mistral"

# Best prompt on the validation sample (chosen before running the test)
BEST_PROMPT = "chain_of_thought"

if len(sys.argv) > 1 and sys.argv[1] == "test":
    run(MODEL, FOLDER, BEST_PROMPT, "test")
else:
    for strategy in STRATEGIES:
        run(MODEL, FOLDER, strategy, "validation")
