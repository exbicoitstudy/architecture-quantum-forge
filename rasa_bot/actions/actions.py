# This files contains your custom actions which can be used to run
# custom Python code.
#
# See this guide on how to implement these action:
# https://rasa.com/docs/rasa/custom-actions


from typing import Any, Text, Dict, List

from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
import requests

RAG_API_URL = "http://rag_api:8000/ask"


class ActionAskDocs(Action):
    def name(self) -> Text:
        return "action_ask_docs"

    def run(
        self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]
    ) -> List[Dict[Text, Any]]:
        user_q = tracker.latest_message.get("text", "").strip()
        try:
            resp = requests.post(RAG_API_URL, json={"q": user_q, "k": 6}, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            answer = data.get("answer") or data.get("text") or "I don't know."
        except Exception as e:
            answer = f"Sorry, backend error: {e}"
        dispatcher.utter_message(text=answer)
        return []