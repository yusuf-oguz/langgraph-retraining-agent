import shutil
from typing import TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

import model
from decide import decide_action

MIN_F1 = 0.9
MAX_TRIES = 3


# shared by all nodes
class State(TypedDict, total=False):
    batch: str  # which week
    report: dict  # F1 and light, before and now
    note: str  # what the person wrote
    action: str  # bad_data, drift or not_sure
    tries: int  # how many times we trained
    new_f1: float  # score of the new model
    approved: bool  # human answer


# nodes: read the state, return only what changed
def check_batch(state):
    train = model.load_train()
    batch = model.load_batch(state["batch"])
    report = {
        "train_f1": model.score(model.PRODUCTION, train),
        "batch_f1": model.score(model.PRODUCTION, batch),
        "train_light": model.light_when_occupied(train),
        "batch_light": model.light_when_occupied(batch),
    }
    print(f"[check_batch] F1 score:  old data {report['train_f1']}, this week {report['batch_f1']}")
    print(f"[check_batch] avg light: old data {report['train_light']}, this week {report['batch_light']}")
    return {"report": report, "tries": 0}


def ask_note(state):
    # stops here until a person writes a note
    note = interrupt("The score is low. What happened this week?")
    return {"note": note}


def decide(state):
    # the LLM reads the note and only picks the action
    decision = decide_action(state["report"], state["note"])
    print(f"[decide] note: {state['note']}")
    print(f"[decide] I understood: {decision.understood}")
    print(f"[decide] I think: {decision.thinking}")
    print(f"[decide] decision: {decision.action}")
    return {"action": decision.action}


def warn(state):
    if state["action"] == "bad_data":
        print("[warn] fix the problem first, the model was not retrained")
    else:
        print("[warn] a person should check this, the model was not retrained")
    return {}


def train(state):
    tries = state["tries"] + 1
    new, _ = model.split_batch(model.load_batch(state["batch"]))
    if tries == 1:
        print("[train] try 1: old data + new data")
        data, forest = pd.concat([model.load_train(), new]), False
    elif tries == 2:
        print("[train] try 2: only new data")
        data, forest = new, False
    else:
        print("[train] try 3: only new data, random forest")
        data, forest = new, True
    model.fit(data, model.CANDIDATE, forest)
    return {"tries": tries}


def evaluate(state):
    _, test = model.split_batch(model.load_batch(state["batch"]))
    new_f1 = model.score(model.CANDIDATE, test)
    print(f"[evaluate] F1 = {new_f1} (needs {MIN_F1})")
    return {"new_f1": new_f1}


def approval(state):
    # stops here until a person says yes or no
    answer = interrupt(f"New model has F1 = {state['new_f1']}. Promote it?")
    print(f"[approval] human said: {'yes' if answer else 'no'}")
    return {"approved": answer}


def promote(state):
    shutil.copy(model.CANDIDATE, model.PRODUCTION)
    print("[promote] new model is in production")
    return {}


# routers: choose the next node
def after_check(state):
    return "ok" if state["report"]["batch_f1"] >= MIN_F1 else "low"


def after_decide(state):
    return state["action"]


def after_evaluate(state):
    if state["new_f1"] >= MIN_F1:
        return "good"
    return "retry" if state["tries"] < MAX_TRIES else "give_up"


def after_approval(state):
    return "yes" if state["approved"] else "no"


def build_graph(checkpointer):
    g = StateGraph(State)

    g.add_node("check_batch", check_batch)
    g.add_node("ask_note", ask_note)
    g.add_node("decide", decide)
    g.add_node("warn", warn)
    g.add_node("train", train)
    g.add_node("evaluate", evaluate)
    g.add_node("approval", approval)
    g.add_node("promote", promote)

    # normal edges always go to the same node, conditional edges ask a router
    g.add_edge(START, "check_batch")
    g.add_conditional_edges("check_batch", after_check, {"ok": END, "low": "ask_note"})
    g.add_edge("ask_note", "decide")
    g.add_conditional_edges("decide", after_decide, {"drift": "train", "bad_data": "warn", "not_sure": "warn"})
    g.add_edge("warn", END)
    g.add_edge("train", "evaluate")
    # "retry" goes back to train, this is the loop
    g.add_conditional_edges("evaluate", after_evaluate, {"good": "approval", "retry": "train", "give_up": END})
    g.add_conditional_edges("approval", after_approval, {"yes": "promote", "no": END})
    g.add_edge("promote", END)

    # the checkpointer saves the state after each step
    return g.compile(checkpointer=checkpointer)
