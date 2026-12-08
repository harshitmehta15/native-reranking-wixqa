"""Checks the metrics, the pipelines, evaluate.py and walkthrough.py without Atlas or an API key.

A fake collection stands in for Atlas. For ticket number i:
  keyword search misses the answer when i is odd (the customer paraphrased),
  vector search misses it when i is a multiple of 4 (the customer typed an exact name),
  hybrid (tuned or 1:1) always has it at rank 4, and $rerank moves it to first when it's in the pool.

Run: python test_offline.py
"""
import contextlib
import csv
import io
import json
import os
import tempfile
from types import SimpleNamespace

os.environ["LLM_PROVIDER"] = "openai"  # the fake chatbot below is OpenAI-shaped; these win over .env
os.environ["CHAT_MODEL"] = ""          # empty means the provider's default model

import data
import evaluate
import walkthrough
from metrics import first_hit, ndcg_at, percentile, recall_at, reciprocal_rank
from pipelines import REFERENCE_SETUPS, SETUPS, build

# Metrics
assert recall_at(["x", "a", "y", "b"], {"a", "b"}) == 1.0
assert recall_at(["x", "a", "y", "b"], {"a", "b"}, 2) == 0.5
assert reciprocal_rank(["x", "y", "a"], {"a"}) == 1 / 3 and reciprocal_rank(["x"], {"a"}) == 0.0
assert abs(ndcg_at(["a", "b", "x"], {"a", "b"}) - 1.0) < 1e-9 and ndcg_at(["x"], {"a"}) == 0.0
assert first_hit(["x", "y", "b"], {"b"}) == 3 and first_hit(["x"], {"b"}) is None
assert percentile(list(range(1, 11)), 95) == 10

# Pipelines: each setup starts with the right stage, and only the _rerank ones end with $rerank
first_stage = {"keyword": "$search", "vector": "$vectorSearch", "hybrid": "$rankFusion", "hybrid_equal": "$rankFusion"}
for setup in SETUPS + REFERENCE_SETUPS:
    pipeline = build(setup, "q", k=20)
    assert first_stage[setup.removesuffix("_rerank")] in pipeline[0]
    assert ("$rerank" in pipeline[-1]) == setup.endswith("_rerank")
fusion_weights = lambda setup: build(setup, "q", 20, (1.0, 1.3))[0]["$rankFusion"]["combination"]["weights"]
assert fusion_weights("hybrid") == {"keyword": 1.0, "vector": 1.3}
assert fusion_weights("hybrid_equal_rerank") == {"keyword": 1.0, "vector": 1.0}   # 1:1 ignores the tuned weights
assert build("vector", "q")[0]["$vectorSearch"]["query"] == {"text": "q"}  # Automated Embedding takes text


class FakeKB:
    def __init__(self, answers):
        self.answers = answers  # question -> needed article id

    @staticmethod
    def question_in(stage):
        if "$search" in stage:
            return stage["$search"]["text"]["query"]
        if "$vectorSearch" in stage:
            return stage["$vectorSearch"]["query"]["text"]
        return FakeKB.question_in(stage["$rankFusion"]["input"]["pipelines"]["keyword"][0])

    def aggregate(self, pipeline):
        question = self.question_in(pipeline[0])
        answer, i = self.answers[question], int(question.split()[-1])
        filler = [f"x{n}" for n in range(20)]
        missing, at_4, at_8 = filler, filler[:3] + [answer] + filler[3:19], filler[:7] + [answer] + filler[7:19]
        if "$search" in pipeline[0]:
            ids = missing if i % 2 else at_8
        elif "$vectorSearch" in pipeline[0]:
            ids = missing if i % 4 == 0 else at_4
        else:
            ids = at_4
        if any("$rerank" in stage for stage in pipeline) and answer in ids:
            ids = [answer] + [d for d in ids if d != answer]
        return [{"_id": d, "title": f"Title {d}", "contents": "text"} for d in ids]

    def find(self, query, projection):
        ids = query["_id"]["$in"] if query else list(self.answers.values())
        return [{"_id": d, "title": f"Title {d}", "contents": "x" * 400} for d in ids]


tickets = [{"id": f"{s}:{i}", "set": s, "ticket": str(i), "question": f"{s} question {i}", "needed": [f"a-{s}-{i}"]}
           for s in ["expertwritten", "simulated"] for i in range(12)]
kb = FakeKB({t["question"]: t["needed"][0] for t in tickets})

with tempfile.TemporaryDirectory() as out:
    argv = ["--out", out, "--runs", "2", "--warmup", "0"]
    summaries = evaluate.main(argv, kb=kb, tickets=tickets)
    expert = summaries[0]
    assert expert["tickets"] == 12 and expert["runs"] == 2
    assert expert["keyword_recall20_mean"] == expert["keyword_rerank_recall20_mean"] == 0.5   # reranking never changes recall
    assert expert["vector_recall20_mean"] == expert["vector_rerank_recall20_mean"] == 0.75
    assert expert["hybrid_recall20_mean"] == expert["hybrid_equal_recall20_mean"] == 1.0
    assert expert["hybrid_mrr_mean"] == 0.25 and expert["hybrid_rerank_mrr_mean"] == 1.0
    assert expert["hybrid_rerank_made_worse_max"] == 0 and expert["hybrid_rerank_made_better_min"] == 12
    assert expert["hybrid_rerank_tokens"] > 0 and expert["hybrid_rerank_cost_per_1k"] > 0
    with open(f"{out}/per_ticket.csv") as f:
        assert sorted({(r["id"], r["run"]) for r in csv.DictReader(f)}) == sorted(
            (t["id"], str(n)) for t in tickets for n in (1, 2))
    with open(f"{out}/walkthrough_candidates.csv") as f:
        candidates = list(csv.DictReader(f))
    slot = lambda name: sorted((c["set"], int(c["ticket"])) for c in candidates if c["slot"] == name)
    both_sets = lambda numbers: [(s, i) for s in ["expertwritten", "simulated"] for i in numbers]
    assert slot("hybrid") == both_sets([0, 4, 8])                  # vector misses, keyword and hybrid find
    assert slot("paraphrase") == both_sets([1, 3, 5, 7, 9, 11])    # keyword misses, vector has it at rank 4
    assert slot("headline") == slot("made_worse") == []
    with open(f"{out}/rerank_effect.csv") as f:
        effect = {(r["slice"], r["setup"], r["start"]): r for r in csv.DictReader(f)}
    assert float(effect[("expertwritten", "hybrid_rerank", "all")]["made_worse_mean"]) == 0
    assert float(effect[("expertwritten", "hybrid_rerank", "2-5")]["tickets_mean"]) == 12
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        again = evaluate.main(argv, kb=kb, tickets=tickets)   # resumes, scores nothing new
    assert "Scoring 0" in printed.getvalue() and again[0]["tickets"] == 12
print("evaluate ok")

# Walkthrough with a fake chatbot: ticket 0 is an exact-name ticket, so vector search misses it
fake_chat = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
    create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Fake reply"))]))))
ticket = {**tickets[0], "answer": "Expert answer"}
lines = []
with tempfile.TemporaryDirectory() as out:
    args = SimpleNamespace(setups=SETUPS, k=20, model="rerank-3", top=3, replies=True, results=out)
    walkthrough.show(kb, ticket, args, (1.0, 1.0), print=lines.append, chat_client=fake_chat)
    with open(f"{out}/replies/ticket_0.jsonl") as f:
        saved = [json.loads(l) for l in f]
assert any(l.strip().startswith("Vector: needed articles at rank none") for l in lines), lines
assert any(l.strip().startswith("Hybrid + $rerank: needed articles at rank [1]") for l in lines), lines
assert sum("Chatbot: Fake reply" in l for l in lines) == 6
assert [r["setup"] for r in saved] == SETUPS and all(r["reply"] == "Fake reply" for r in saved)
assert saved[0]["provider"] == "openai" and saved[0]["model"] == "gpt-6-luna" and saved[0]["ticket"] == "0"
print("walkthrough ok")

# Your own data: a tickets file with string ids and no "set", which become the single set "custom"
with tempfile.TemporaryDirectory() as out:
    path = f"{out}/tickets.jsonl"
    with open(path, "w") as f:
        for i in range(12):
            f.write(json.dumps({"id": f"T-{i}", "question": f"own question {i}", "article_ids": [f"doc-{i}"]}) + "\n")
    own_kb = FakeKB({f"own question {i}": f"doc-{i}" for i in range(12)})
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        summaries = evaluate.main(["--tickets", path, "--out", out, "--runs", "1", "--warmup", "0"], kb=own_kb)
    assert summaries[0]["slice"] == "custom" and summaries[0]["tickets"] == 12
    assert "tuned on the same tickets they're scored on" in printed.getvalue()   # one set: weights are in-sample
    assert "custom" in json.loads(open(f"{out}/weights.json").read())
    with open(f"{out}/walkthrough_candidates.csv") as f:
        hybrid_slot = [(c["set"], c["ticket"]) for c in csv.DictReader(f) if c["slot"] == "hybrid"]
    assert hybrid_slot == [("custom", "T-0"), ("custom", "T-4"), ("custom", "T-8")]
    lines = []
    with contextlib.redirect_stdout(io.StringIO()) as shown:
        walkthrough.main(["T-4", "--tickets", path, "--results", out], kb=own_kb)
    assert "=== Ticket T-4 (custom) ===" in shown.getvalue()
    assert "Vector: needed articles at rank none" in shown.getvalue()
    with open(path, "a") as f:
        f.write(json.dumps({"id": "T-12", "question": "no article ids"}) + "\n")
    try:
        data.load_tickets(path=path)
        raise AssertionError("a ticket without article_ids should be rejected")
    except SystemExit as e:
        assert "line 13: missing article_ids" in str(e)
print("own data ok")
