'''
mistral/run_all.py

Runs every experiment with Mistral 7B (mistral:7b), one after the other:
the 4 prompts on the validation sample and the final evaluation on the test sample.
Results go to results/mistral/.

Run from the project root:  python src/mistral/run_all.py
'''

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = ["zero_shot.py", "definitions.py", "few_shot.py", "chain_of_thought.py",
           os.path.join("..", "final_evaluation", "mistral_few_shot.py")]  # final evaluation (test)

for script in SCRIPTS:
    print(f"\n===== {script} =====")
    subprocess.run([sys.executable, os.path.join(HERE, script)], check=True)

print("\nDone! Results in results/mistral/")
