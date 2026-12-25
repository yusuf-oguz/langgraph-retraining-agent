import sys

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import model
from graph import build_graph

DB = str(model.ROOT / "checkpoints.db")
CONFIG = {"configurable": {"thread_id": "weekly-check"}}
COMMANDS = ["check", "continue", "normal", "reset"]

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


def read_approval(question):
    print(f"\n{question}")
    print("  1) yes")
    print("  2) no")
    print("  3) decide later")
    answer = ""
    while answer not in ("1", "2", "3"):
        answer = input("> ").strip()
    print()
    return answer


def waiting_for(app):
    return app.get_state(CONFIG).next


def finish(app):
    question = app.get_state(CONFIG).interrupts[0].value
    answer = read_approval(question)
    if answer == "3":
        print("State is saved. Next: python run.py continue")
    else:
        app.invoke(Command(resume=answer == "1"), CONFIG)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        sys.exit(f"usage: python run.py [{' | '.join(COMMANDS)}]")
    command = sys.argv[1]

    if command == "reset" or not model.PRODUCTION.exists():
        model.fit(model.load_train(), model.PRODUCTION)
        print("production model trained on the old data")

    with SqliteSaver.from_conn_string(DB) as saver:
        app = build_graph(saver)

        if command == "continue":
            if waiting_for(app) != ("approval",):
                sys.exit("nothing is waiting for approval")
            finish(app)
            return

        saver.delete_thread("weekly-check")
        if command == "reset":
            return

        week = "low_light" if command == "check" else "normal"
        result = app.invoke({"batch": week}, CONFIG)

        if waiting_for(app) == ("ask_note",):
            note = read_note(result["__interrupt__"][0].value)
            app.invoke(Command(resume=note), CONFIG)
        else:
            print("The score is fine, nothing to do.")

        if waiting_for(app) == ("approval",):
            finish(app)


if __name__ == "__main__":
    main()
