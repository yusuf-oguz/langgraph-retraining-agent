import sys

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import model
from graph import build_graph

DB = str(model.ROOT / "checkpoints.db")
CONFIG = {"configurable": {"thread_id": "weekly-check"}}
COMMANDS = ["check", "normal", "approve", "reject", "reset"]

NOTES = {
    "1": "The light sensor has a loose cable since Monday.",
    "2": "Old lamps were replaced with softer LED panels.",
}


def read_note(question):
    print(f"\n{question}")
    for key, note in NOTES.items():
        print(f"  {key}) {note}")
    print("  or write your own note")
    answer = ""
    while not answer:
        answer = input("> ").strip()
    print()
    return NOTES.get(answer, answer)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        sys.exit(f"usage: python run.py [{' | '.join(COMMANDS)}]")
    command = sys.argv[1]

    if command == "reset" or not model.PRODUCTION.exists():
        model.fit(model.load_train(), model.PRODUCTION)
        print("production model trained on the old data")

    with SqliteSaver.from_conn_string(DB) as saver:
        app = build_graph(saver)

        if command in ("approve", "reject"):
            if app.get_state(CONFIG).next != ("approval",):
                sys.exit("nothing is waiting for approval")
            app.invoke(Command(resume=command == "approve"), CONFIG)
            return

        saver.delete_thread("weekly-check")
        if command == "reset":
            return

        week = "low_light" if command == "check" else "normal"
        result = app.invoke({"batch": week}, CONFIG)

        if app.get_state(CONFIG).next == ("ask_note",):
            note = read_note(result["__interrupt__"][0].value)
            result = app.invoke(Command(resume=note), CONFIG)

        if app.get_state(CONFIG).next == ("approval",):
            print(f"\nPAUSED: {result['__interrupt__'][0].value}")
            print("State is saved. Next: python run.py approve (or reject)")
        elif not result.get("action"):
            print("The score is fine, nothing to do.")


if __name__ == "__main__":
    main()
