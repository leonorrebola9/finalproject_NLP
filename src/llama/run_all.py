'''
llama/run_all.py

Runs every experiment with Llama 3.1 8B (llama3.1:8b), one after the other:
the 4 prompts on the validation sample and the final evaluation on the test sample.
Results go to results/llama/.

Run from the project root:  python src/llama/run_all.py
'''

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = ["zero_shot.py", "definitions.py", "few_shot.py", "chain_of_thought.py",
           os.path.join("..", "final_evaluation", "llama_few_shot.py")]  # final evaluation (test)

for script in SCRIPTS:
    print(f"\n===== {script} =====")
    subprocess.run([sys.executable, os.path.join(HERE, script)], check=True)

print("\nDone! Results in results/llama/")
