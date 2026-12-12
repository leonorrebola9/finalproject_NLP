'''
llama/run_all.py

Runs the 4 prompts (version 2) with Llama 3.1 8B (Meta) (llama3.1:8b) on the VALIDATION sample,
one after the other. Results go to results/llama/.

The test sample is NOT run here: first compare the prompts on validation,
choose the best one and only then run src/final_evaluation/llama_final.py.

Run from the project root:  python src/llama/run_all.py
'''

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = ["zero_shot.py", "definitions.py", "few_shot.py", "chain_of_thought.py"]

for script in SCRIPTS:
    print(f"\n===== {script} =====")
    subprocess.run([sys.executable, os.path.join(HERE, script)], check=True)

print("\nDone! Results in results/llama/")
