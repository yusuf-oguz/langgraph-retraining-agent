# Retraining agent with LangGraph

A small agent that checks a model every week and decides what to do: nothing, warn about bad data, or retrain. A human approves the new model before it goes to production.

The model predicts if a room is occupied from temperature, humidity, light and CO2.

```mermaid
graph LR
    S([start]) --> check_batch --> decide
    decide -->|healthy| E([end])
    decide -->|bad_data| warn --> E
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
python run.py healthy     # normal week, nothing to do
python run.py bad_data    # sensor problem, no retraining
python run.py drift       # new lamps, retrain and wait for approval
python run.py approve     # continue from the saved state (or: reject)
```

`bad_data` and `drift` use the same numbers. The light values drop to 40% and F1 falls from 0.97 to 0.07 in both. Only the note from the facility team is different, and that is what the LLM has to read.

In the `drift` week the first try (old + new data) gets F1 0.80, below the 0.90 limit. The graph goes back to `train`, uses only the new data and gets 0.98. Then it stops at `approval`. The program exits there, and `approve` continues from `checkpoints.db` without training again.

## Files

- `graph.py`: state, nodes and edges
- `decide.py`: LLM call and the rule fallback
- `model.py`: data loading, training, scoring
- `run.py`: command line

## Data

[Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection) from UCI (Candanedo and Feldheim, 2016), CC BY 4.0. `train.csv` is the original training set and `new_week.csv` is the second test set, with values rounded to two decimals. The lower light values and the notes are made up for this demo. It also assumes the true labels of the new week are already known.
