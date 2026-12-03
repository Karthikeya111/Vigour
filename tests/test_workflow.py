"""End-to-end API tests on the real LangGraph graph. Only the LLM is faked."""
import time

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import agents.orchestrator as orchestrator
import agents.planner_agent as planner
import agents.research_agent as research
import api.main as main

REQUEST = {
    "destination": "Bali, Indonesia", "travel_dates": "7 days",
    "budget_range": "$2000", "interests": "temples", "num_travelers": 2,
}


class FakeLLM:
    """Returns a numbered reply and never calls tools."""
    calls = 0

    def __init__(self, *args, **kwargs):
        pass

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        FakeLLM.calls += 1
        return AIMessage(content=f"reply {FakeLLM.calls}")


@pytest.fixture
def client(monkeypatch):
    for module in (orchestrator, planner, research):
        monkeypatch.setattr(module, "ChatGoogleGenerativeAI", FakeLLM)
    monkeypatch.setattr(orchestrator, "_graph", None)
    main.plan_registry.clear()
    with TestClient(main.app) as test_client:
        yield test_client


def wait_for(client, plan_id, stage):
    for _ in range(100):
        body = client.get(f"/plan/{plan_id}").json()
        if body["workflow_stage"] == stage:
            return body
        time.sleep(0.05)
    pytest.fail(f"never reached {stage}, last stage was {body['workflow_stage']}")


def start(client):
    plan_id = client.post("/plan", json=REQUEST).json()["plan_id"]
    return plan_id, wait_for(client, plan_id, "awaiting_review")


def review(client, plan_id, action, feedback=None):
    return client.post(f"/plan/{plan_id}/review", json={"action": action, "feedback": feedback})


def test_pauses_for_review_then_finalizes(client):
    plan_id, draft = start(client)
    assert draft["draft_itinerary"]
    assert client.get(f"/plan/{plan_id}/final").status_code == 409  # not before approval

    assert review(client, plan_id, "approve").status_code == 202
    wait_for(client, plan_id, "finalized")
    assert client.get(f"/plan/{plan_id}/final").json()["final_plan"]


def test_each_revision_counts_once_and_the_limit_holds(client):
    plan_id, draft = start(client)
    for expected in range(1, main.MAX_REVISIONS + 1):
        assert review(client, plan_id, "reject", "slower pace").status_code == 202
        revised = wait_for(client, plan_id, "awaiting_review")
        assert revised["revision_count"] == expected
        assert revised["draft_itinerary"] != draft["draft_itinerary"]
        draft = revised

    assert review(client, plan_id, "reject", "again").status_code == 409
    assert review(client, plan_id, "approve").status_code == 202


def test_reject_needs_feedback(client):
    plan_id, _ = start(client)
    assert review(client, plan_id, "reject").status_code == 422


def test_unknown_plan_is_404(client):
    assert client.get("/plan/nope").status_code == 404
