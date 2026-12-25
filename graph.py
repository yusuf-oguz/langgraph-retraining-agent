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
    report: dict  # F1, light and the team note
    action: str  # healthy, bad_data or drift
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
        "note": model.BATCHES[state["batch"]]["note"],
    }
    print(f"[check_batch] F1: {report['train_f1']} -> {report['batch_f1']}")
    print(f"[check_batch] light: {report['train_light']} -> {report['batch_light']}")
    print(f"[check_batch] note: {report['note']}")
    return {"report": report, "tries": 0}


def decide(state):
    # the LLM only picks the action
    decision, source = decide_action(state["report"])
    print(f"[decide] {source} says: {decision.action}")
    print(f"[decide] reason: {decision.reason}")
    return {"action": decision.action}


def warn(state):
    print("[warn] fix the data first, the model was not retrained")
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
    # stops here until a human answers
    answer = interrupt(f"New model has F1 = {state['new_f1']}. Promote it?")
    print(f"[approval] human said: {'yes' if answer else 'no'}")
    return {"approved": answer}


def promote(state):
    shutil.copy(model.CANDIDATE, model.PRODUCTION)
    print("[promote] new model is in production")
    return {}


# routers: choose the next node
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
    g.add_node("decide", decide)
    g.add_node("warn", warn)
    g.add_node("train", train)
    g.add_node("evaluate", evaluate)
    g.add_node("approval", approval)
    g.add_node("promote", promote)

    # normal edges always go to the same node, conditional edges ask a router
    g.add_edge(START, "check_batch")
    g.add_edge("check_batch", "decide")
    g.add_conditional_edges("decide", after_decide, {"healthy": END, "bad_data": "warn", "drift": "train"})
    g.add_edge("warn", END)
    g.add_edge("train", "evaluate")
    # "retry" goes back to train, this is the loop
    g.add_conditional_edges("evaluate", after_evaluate, {"good": "approval", "retry": "train", "give_up": END})
    g.add_conditional_edges("approval", after_approval, {"yes": "promote", "no": END})
    g.add_edge("promote", END)

    # the checkpointer saves the state after each step
    return g.compile(checkpointer=checkpointer)
