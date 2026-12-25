# Retraining agent with LangGraph

A small agent that checks a model every week and decides what to do. If the score is low, it asks a person what happened, reads the note and either warns or retrains. A human approves the new model before it goes to production.

The model predicts if a room is occupied from temperature, humidity, light and CO2.

```mermaid
graph LR
    S([start]) --> check_batch
    check_batch -->|ok| E([end])
    check_batch -->|low| ask_note --> decide
    decide -->|bad_data| warn --> E
    decide -->|not_sure| warn
    decide -->|drift| train --> evaluate
    evaluate -->|retry| train
    evaluate -->|give_up| E
    evaluate -->|good| approval
    approval -->|yes| promote --> E
    approval -->|no| E
```

## Setup

Python 3.11+

```
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

The `decide` step asks Gemini. Copy `.env.example` to `.env` and add a key from [Google AI Studio](https://aistudio.google.com/apikey). Without a key (or without internet) the agent uses simple rules, so the demo still runs.

## Run

```
python run.py reset       # train the first model, clear saved state
python run.py normal      # normal week, nothing to do (with the first model)
python run.py check       # week with low light, asks what happened
python run.py continue    # answer later, from the saved state
```

In the `check` week the light values drop to 40% and F1 falls from 0.97 to 0.07. The numbers do not say why. The agent asks for a note: pick 1 (loose sensor cable), 2 (new lamps) or write your own. The LLM reads the note, prints what it understood and chooses `bad_data`, `drift` or `not_sure`. Only `drift` leads to training.

After `drift`, the first try (old + new data) gets F1 0.80, below the 0.90 limit. The graph goes back to `train`, uses only the new data and gets 0.98. Then it stops at `approval` and asks: yes, no or decide later. With "decide later" the program exits, and `continue` goes on from `checkpoints.db` without training again.

## Files

- `graph.py`: state, nodes and edges
- `decide.py`: LLM call and the rule fallback
- `model.py`: data loading, training, scoring
- `run.py`: command line

## Data

[Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection) from UCI (Candanedo and Feldheim, 2016), CC BY 4.0. `train.csv` is the original training set and `new_week.csv` is the second test set, with values rounded to two decimals. The lower light values are made up for this demo. It also assumes the true labels of the new week are already known.
