import os
from typing import Literal

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel

load_dotenv()
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

PROMPT = """You monitor a model that predicts if a room is occupied.
A new week of data arrived. Choose one action:
- healthy: the model still works well
- bad_data: the data is wrong, so retraining would teach the model wrong values
- drift: the data is correct but the world changed, so the model needs retraining

F1 at training time: {train_f1}
F1 on the new week: {batch_f1}
Average light in occupied hours, training: {train_light}
Average light in occupied hours, new week: {batch_light}
Note from the team: {note}

Give the reason in one short, simple sentence."""


class Decision(BaseModel):
    action: Literal["healthy", "bad_data", "drift"]
    reason: str


def ask_llm(report):
    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options={"timeout": 10000},
    )
    response = client.models.generate_content(
        model=MODEL,
        contents=PROMPT.format(**report),
        config={
            "response_mime_type": "application/json",
            "response_schema": Decision,
            "temperature": 0,
        },
    )
    return Decision.model_validate_json(response.text)


def ask_rules(report):
    if report["batch_f1"] >= 0.9:
        return Decision(action="healthy", reason="F1 is still high.")
    if any(word in report["note"].lower() for word in ("sensor", "cable", "broken")):
        return Decision(action="bad_data", reason="The note mentions a sensor problem.")
    return Decision(action="drift", reason="F1 dropped and no sensor problem is reported.")


def decide_action(report):
    if os.getenv("GEMINI_API_KEY"):
        try:
            return ask_llm(report), "LLM"
        except Exception as error:
            print(f"  LLM not available ({type(error).__name__}), using rules")
    return ask_rules(report), "rules"
