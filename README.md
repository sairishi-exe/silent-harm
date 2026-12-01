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
```

`05` needs `TYPESAFE_API_KEY` (Jev) in `.env` alongside `OPENROUTER_API_KEY`.

Each script writes to an `outputs/` folder next to it. `02` rewrites `messages.csv` from scratch, so always run `03` after it.
