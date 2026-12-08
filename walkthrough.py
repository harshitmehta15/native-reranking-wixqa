"""Show one ticket going through each setup: where the needed articles rank, and the chatbot's reply.

This is how the before and after examples in the blog were made. It uses the hybrid weights saved
by evaluate.py, so run that first. Add --replies to generate the chatbot's answer for each setup.
Every reply is appended to results/replies/ticket_<id>.jsonl with the provider, model, hybrid weights and
articles it read, because Claude replies can vary between runs and the blog quotes the saved ones.

Usage:
  python walkthrough.py 139 113 25                      # WixQA expert-written ticket numbers
  python walkthrough.py 139 --setups vector vector_rerank --replies
  python walkthrough.py 12 --set simulated              # a WixQA simulated ticket
  python walkthrough.py 1042 --tickets my_tickets.jsonl # your own tickets, by id
"""
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # before importing chatbot, which reads LLM_PROVIDER at import

import chatbot  # noqa: E402
from data import load_tickets  # noqa: E402
from evaluate import weights_for  # noqa: E402
from pipelines import EQUAL_WEIGHTS, LABELS, REFERENCE_SETUPS, SETUPS, build  # noqa: E402


def show(kb, ticket, args, weights, print=print, chat_client=None):
    needed = set(ticket["needed"])
    titles = {d["_id"]: d["title"] for d in kb.find({"_id": {"$in": list(needed)}}, {"title": 1})}
    print(f"\n=== Ticket {ticket['ticket']} ({ticket['set']}) ===")
    print(f"Question: {ticket['question']}")
    if ticket.get("answer"):
        print(f"Reference answer: {ticket['answer'][:400]}")
    print("Needed articles: " + " | ".join(titles.get(a, a) for a in ticket["needed"]))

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
        "set": ticket["set"], "ticket": ticket["ticket"], "setup": setup,
        "provider": chatbot.LLM_PROVIDER, "model": chatbot.CHAT_MODEL,
        "weights": list(EQUAL_WEIGHTS if setup.startswith("hybrid_equal") else weights),
        "question": ticket["question"],
        "articles_read": [d["title"] for d in docs[:chatbot.ARTICLES_READ]],
        "reply": answer,
    }
    replies = Path(folder) / "replies"
    replies.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^\w.-]", "_", ticket["ticket"])  # ticket ids from your file may not be safe file names
    with open(replies / f"ticket_{name}.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")


def pick(pool, wanted):
    matches = [t for t in pool if t["ticket"] == wanted]
    if not matches:
        raise SystemExit(f"No ticket with id {wanted}.")
    if len(matches) > 1:
        raise SystemExit(f"Ticket {wanted} is in sets {', '.join(t['set'] for t in matches)}. Choose one with --set.")
    return matches[0]


def main(argv=None, kb=None, tickets=None, chat_client=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="+", metavar="ticket", help="ticket ids (WixQA: the ticket's number in its set)")
    parser.add_argument("--tickets", help="JSON Lines file with your own tickets (default: WixQA; format in data.py)")
    parser.add_argument("--set", help="set the ids belong to (WixQA default: expertwritten)")
    parser.add_argument("--setups", nargs="+", choices=SETUPS + REFERENCE_SETUPS, default=SETUPS)
    parser.add_argument("--replies", action="store_true", help="generate the chatbot reply for each setup")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--model", default="rerank-3")
    parser.add_argument("--top", type=int, default=5, help="how many results to print per setup")
    parser.add_argument("--results", default="results",
                        help="folder with weights.json from evaluate.py; replies are saved here too")
    args = parser.parse_args(argv)

    weights_file = Path(args.results) / "weights.json"
    if weights_file.exists():
        weights = {s: tuple(w) for s, w in json.loads(weights_file.read_text()).items()}
    else:
        print(f"No {weights_file}, so hybrid search uses equal weights. Run evaluate.py first to tune them.")
        weights = {"default": (1.0, 1.0)}
    if kb is None:
        from data import collection
        kb = collection()
    if tickets is None:
        sets = [args.set] if args.set else (None if args.tickets else ["expertwritten"])
        pool = load_tickets(sets, path=args.tickets)
        tickets = [pick(pool, wanted) for wanted in args.ids]
    for ticket in tickets:
        show(kb, ticket, args, weights_for(weights, ticket["set"]), chat_client=chat_client)
    if args.replies:
        print(f"\nReplies appended to {Path(args.results) / 'replies'}/")


if __name__ == "__main__":
    main()
