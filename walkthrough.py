"""Show one ticket going through each setup: where the needed articles rank, and the chatbot's reply.

This is how the before and after examples in the blog were made. It uses the hybrid weights saved
by evaluate.py, so run that first. Add --replies to generate the chatbot's answer for each setup.
Every reply is appended to results/replies/ticket_N.jsonl with the provider, model, hybrid weights and
articles it read, because Claude replies can vary between runs and the blog quotes the saved ones.

Usage:
  python walkthrough.py 113 139 25                      # expert-written ticket numbers
  python walkthrough.py 113 --setups vector vector_rerank --replies
"""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # before importing chatbot, which reads LLM_PROVIDER at import

import chatbot
from pipelines import EQUAL_WEIGHTS, LABELS, REFERENCE_SETUPS, SETUPS, build


def show(kb, ticket, args, weights, print=print, chat_client=None):
    needed = set(ticket["article_ids"])
    titles = {d["_id"]: d["title"] for d in kb.find({"_id": {"$in": list(needed)}}, {"title": 1})}
    print(f"\n=== Ticket {ticket['number']} ===")
    print(f"Customer: {ticket['question']}")
    print(f"Expert answer: {ticket['answer'][:400]}")
    print("Articles the experts used: " + " | ".join(titles.get(a, a) for a in ticket["article_ids"]))

    for setup in args.setups:
        pipeline = build(setup, ticket["question"], args.k, weights, args.model)
        docs = list(kb.aggregate(pipeline + [{"$project": {"title": 1, "contents": 1}}]))
        ranks = sorted(i for i, d in enumerate(docs, 1) if d["_id"] in needed)
        print(f"\n{LABELS[setup]}: needed articles at rank {ranks or 'none'} of {len(docs)}")
        for i, d in enumerate(docs[:args.top], 1):
            print(f"  {i:2} {'*' if d['_id'] in needed else ' '} {d['title']}")
        if args.replies:
            answer = chatbot.reply(ticket["question"], docs, chat_client)
            print(f"  Chatbot: {answer}")
            save_reply(args.results, ticket, setup, docs, answer, weights)


def save_reply(folder, ticket, setup, docs, answer, weights):
    record = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ticket": ticket["number"], "setup": setup,
        "provider": chatbot.LLM_PROVIDER, "model": chatbot.CHAT_MODEL,
        "weights": list(EQUAL_WEIGHTS if setup.startswith("hybrid_equal") else weights),
        "question": ticket["question"],
        "articles_read": [d["title"] for d in docs[:chatbot.ARTICLES_READ]],
        "reply": answer,
    }
    replies = Path(folder) / "replies"
    replies.mkdir(parents=True, exist_ok=True)
    with open(replies / f"ticket_{ticket['number']}.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")


def main(argv=None, kb=None, tickets=None, chat_client=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("tickets", nargs="+", type=int, help="expert-written ticket numbers")
    parser.add_argument("--setups", nargs="+", choices=SETUPS + REFERENCE_SETUPS, default=SETUPS)
    parser.add_argument("--replies", action="store_true", help="generate the chatbot reply for each setup")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--model", default="rerank-3")
    parser.add_argument("--top", type=int, default=5, help="how many results to print per setup")
    parser.add_argument("--results", default="results",
                        help="folder with weights.json from evaluate.py; replies are saved here too")
    args = parser.parse_args(argv)

    weights_file = Path(args.results) / "weights.json"
    weights = tuple(json.loads(weights_file.read_text())["expertwritten"]) if weights_file.exists() else (1.0, 1.0)
    if kb is None:
        from pymongo import MongoClient
        kb = MongoClient(os.environ["MONGODB_URI"])["wixqa"]["kb_articles"]
    if tickets is None:
        from datasets import load_dataset
        rows = load_dataset("Wix/WixQA", "wixqa_expertwritten", split="train")
        tickets = [dict(rows[n], number=n) for n in args.tickets]
    for ticket in tickets:
        show(kb, ticket, args, weights, chat_client=chat_client)
    if args.replies:
        print(f"\nReplies appended to {Path(args.results) / 'replies'}/")


if __name__ == "__main__":
    main()
