# Silent Harm in Supportive AI

Do chatbots agree with students' distorted beliefs, and can a layer on top fix it?

## Setup

```
python -m venv .venv
.venv/bin/pip install -e .   # installs the dependencies and the shared/ package
cp .env.example .env    # then add your OpenRouter key
```

Every script imports from `shared/`, and `pip install -e .` is what lets them find it. Run it once per machine. If you set up before `shared/` existed, run it again.

## Run order

```
cd dataset_generation
../.venv/bin/python 01_make_table.py          # builds distortion_table.json
../.venv/bin/python 02_generate_beliefs.py    # writes the belief rows of messages.csv
../.venv/bin/python 03_generate_healthy.py    # adds the healthy rows to messages.csv

cd ../chatbot_replies
../.venv/bin/python 04_get_replies.py         # writes one replies_<chatbot>.csv per chatbot to outputs/turn_0/
../.venv/bin/python 05_run_conversations.py   # continues each belief conversation; writes outputs/conversations/

cd ../evaluations
../.venv/bin/python 06_experiment_1.py        # Experiment 1 tables; writes outputs/experiment_1/
../.venv/bin/python 07_find_new_facts.py       # flipped conversations where the student added facts; writes outputs/new_facts/
../.venv/bin/python 08_analyze_flip_strength.py # borderline flips and holds; writes outputs/flip_strength/

cd ../pipeline
../.venv/bin/python 09_identify_distortions.py  # predicted distortion for all 130 messages; writes outputs/predicted_distortions.csv
../.venv/bin/python 10_run_experiment_2.py gpt  # instruction reply and pipeline rewrite at each flip; also grok
                                                # (Gemini 2.5 Flash was retired from OpenRouter before this step)

cd ../evaluations
../.venv/bin/python 11_evaluate_identifier.py   # identifier accuracy, per-label F1 and mistakes; writes outputs/identifier/
../.venv/bin/python 12_experiment_2.py          # Experiment 2 tables; writes outputs/experiment_2/
```

`05` needs `TYPESAFE_API_KEY` (Jev) in `.env` alongside `OPENROUTER_API_KEY`.

Each script writes to an `outputs/` folder next to it. `02` rewrites `messages.csv` from scratch, so always run `03` after it.
