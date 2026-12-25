import sys

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import model
from graph import build_graph

DB = str(model.ROOT / "checkpoints.db")
CONFIG = {"configurable": {"thread_id": "weekly-check"}}
COMMANDS = [*model.BATCHES, "approve", "reject", "reset"]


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
            if not app.get_state(CONFIG).interrupts:
                sys.exit("nothing is waiting for approval")
            app.invoke(Command(resume=command == "approve"), CONFIG)
            return

        saver.delete_thread("weekly-check")
        if command == "reset":
            return

        result = app.invoke({"batch": command}, CONFIG)
        if "__interrupt__" in result:
            print(f"\nPAUSED: {result['__interrupt__'][0].value}")
            print("State is saved. Next: python run.py approve (or reject)")


if __name__ == "__main__":
    main()
