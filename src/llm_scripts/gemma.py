'''
gemma.py

All the experiments with Gemma 3 4B (Google), run locally with Ollama (gemma3:4b).

    python src/gemma.py         -> the 4 prompts on the VALIDATION sample (200 comments)
    python src/gemma.py test    -> the best prompt on the TEST sample (600 comments), run only once

Results go to results/gemma/. The prompts are in prompts.py and the shared code in evaluation.py.
'''

import sys
from evaluation import run, STRATEGIES

MODEL = "gemma3:4b"
FOLDER = "gemma"

# Best prompt on the validation sample (chosen before running the test)
BEST_PROMPT = "chain_of_thought"

if len(sys.argv) > 1 and sys.argv[1] == "test":
    run(MODEL, FOLDER, BEST_PROMPT, "test")
else:
    for strategy in STRATEGIES:
        run(MODEL, FOLDER, strategy, "validation")
