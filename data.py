"""Where the data comes from: the Atlas collection with the articles, and the tickets to score.

By default this is WixQA: the Wix Help Center in wixqa.kb_articles, and WixQA's tickets from Hugging Face.
To use your own data, set MONGODB_DB and MONGODB_COLLECTION in .env, load your articles with
`load_data.py --articles`, and pass your tickets to evaluate.py and walkthrough.py with `--tickets`.

A tickets file is JSON Lines, one ticket per line:
  {"id": "1042", "question": "How do I ...?", "article_ids": ["a-17", "a-230"], "answer": "...", "set": "real"}
id, question and article_ids are required. article_ids are the ids of the articles that answer the ticket,
as in your articles file. answer (the reference answer, shown by walkthrough.py) and set are optional.
"""
import json
import os
import random

WIXQA_SETS = {"expertwritten": "wixqa_expertwritten", "simulated": "wixqa_simulated", "synthetic": "wixqa_synthetic"}
DEFAULT_SET = "custom"  # set name for tickets in your file that don't have one


def collection():
    """The articles collection: MONGODB_DB.MONGODB_COLLECTION, wixqa.kb_articles by default."""
    from pymongo import MongoClient
    db = os.environ.get("MONGODB_DB") or "wixqa"
    name = os.environ.get("MONGODB_COLLECTION") or "kb_articles"
    return MongoClient(os.environ["MONGODB_URI"])[db][name]


def read_jsonl(path, required):
    rows = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [key for key in required if key not in row]
            if missing:
                raise SystemExit(f"{path} line {n}: missing {', '.join(missing)}")
            rows.append(row)
    return rows


def load_tickets(sets=None, sample=None, path=None, seed=7):
    """Tickets from your JSON Lines file (path) or from WixQA, optionally N random tickets per set.

    Returns dicts with id ("set:ticket"), set, ticket, question, needed (article ids) and answer.
    sets=None means every set in your file. For WixQA, sets is required.
    """
    if path:
        by_set = {}
        for row in read_jsonl(path, ["id", "question", "article_ids"]):
            by_set.setdefault(row.get("set") or DEFAULT_SET, []).append(row)
        sets = sets or list(by_set)
    else:
        from datasets import load_dataset
        unknown = [s for s in sets if s not in WIXQA_SETS]
        if unknown:
            raise SystemExit(f"Unknown WixQA set {', '.join(unknown)}. Choose from {', '.join(WIXQA_SETS)}.")
        by_set = {s: [dict(row, id=i) for i, row in enumerate(load_dataset("Wix/WixQA", WIXQA_SETS[s], split="train"))]
                  for s in sets}
    unknown = [s for s in sets if s not in by_set]
    if unknown:
        raise SystemExit(f"No tickets in set {', '.join(unknown)}. Sets found: {', '.join(by_set)}.")

    tickets = []
    for name in sets:
        rows = by_set[name]
        if sample:
            rows = [rows[i] for i in sorted(random.Random(seed).sample(range(len(rows)), min(sample, len(rows))))]
        tickets += [{"id": f"{name}:{row['id']}", "set": name, "ticket": str(row["id"]), "question": row["question"],
                     "needed": [str(a) for a in row["article_ids"]], "answer": row.get("answer") or ""}
                    for row in rows]
    return tickets
