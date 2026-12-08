"""Score every setup on WixQA or your own tickets: retrieval quality, latency and reranking cost.

How it works:
  1. Tune the hybrid weights first, so $rerank is compared against tuned fusion, not default settings.
     The weights for each set of tickets are chosen on the other sets (for WixQA, the expert-written
     tickets' weights on the simulated questions, and the other way round), so no ticket is scored
     with weights it helped pick.
  2. Warm up: run every setup on the first few tickets and throw the results away, so cold caches
     don't land in the latency numbers.
  3. Score every ticket through all setups, --runs times. Each run is a full independent pass with
     its own rankings and latencies. Results are saved as they finish, so an interrupted run picks
     up where it stopped.
  4. Write a summary with the spread across runs, how $rerank changed tickets depending on where the
     first stage put the answer, a per-ticket CSV, and tickets worth showing in the blog.

The six core setups are keyword, vector and hybrid, each with and without $rerank. Hybrid with equal
weights (1:1) is scored too, for reference.

Usage:
  python evaluate.py                                  # 200 expert-written tickets + 200 simulated, 3 runs
  python evaluate.py --sample 20 --runs 1             # quick test on 20 tickets per set
  python evaluate.py --k 50 --runs 1 --out results_k50  # rerank 50 candidates instead of 20
  python evaluate.py --sets synthetic --runs 1        # the 6,221 LLM-written questions (large)
  python evaluate.py --tickets my_tickets.jsonl       # your own tickets (format in data.py)
"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads .env; variables already set in the shell take precedence

from data import load_tickets
from metrics import first_hit, ndcg_at, percentile, recall_at, reciprocal_rank
from pipelines import LABELS, REFERENCE_SETUPS, SETUPS, build, hybrid

ALL_SETUPS = SETUPS + REFERENCE_SETUPS
RERANK_SETUPS = [s for s in ALL_SETUPS if s.endswith("_rerank")]
METRICS = ["recall20", "recall5", "mrr", "ndcg10"]
# Above 80/61 ≈ 1.31 the fused top k equals one side's top k.
RATIOS = [1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3]  # vector:keyword
WEIGHT_GRID = [(1.0, r) for r in RATIOS]          # (keyword, vector)
PRICE_PER_MILLION_TOKENS = {"rerank-3": 0.05, "rerank-3-lite": 0.02, "rerank-2.5": 0.05, "rerank-2.5-lite": 0.02}
CHARS_PER_TOKEN = 4  # rough estimate. Check real usage on the Native Reranking Usage page in Atlas.
# WixQA's synthetic questions are written by an LLM from the articles, so they're never used to tune
# weights, pick walkthrough tickets or split by articles needed. Name a set "synthetic" to get the same.
SYNTHETIC = "synthetic"


def run(kb, pipeline):
    """Run a pipeline and return (article ids in rank order, milliseconds)."""
    start = time.perf_counter()
    ids = [doc["_id"] for doc in kb.aggregate(pipeline + [{"$project": {"_id": 1}}])]
    return ids, (time.perf_counter() - start) * 1000


def tune_weights(kb, tickets, k):
    """Pick the (keyword, vector) weights with the best average nDCG@10 for each set, tuned on the other sets.

    A set with no other set to tune on is tuned on itself, which flatters hybrid search, so this warns.
    "default" holds the weights tuned on every set, for sets scored later that weren't loaded now.
    """
    tune_on = {t["set"] for t in tickets} - {SYNTHETIC}
    scores = {}
    for t in tickets:
        if t["set"] in tune_on:
            needed = set(t["needed"])
            scores.setdefault(t["set"], []).append(
                {w: ndcg_at(run(kb, hybrid(t["question"], k, w))[0], needed) for w in WEIGHT_GRID})

    def best(on_sets):
        rows = [r for s in on_sets for r in scores[s]]
        return max(WEIGHT_GRID, key=lambda w: statistics.mean(r[w] for r in rows))

    weights = {"default": best(tune_on)}
    for s in sorted({t["set"] for t in tickets}):
        others = tune_on - {s}
        if not others:
            print(f"Warning: '{s}' is the only set, so its hybrid weights are tuned on the same tickets they're "
                  "scored on. That flatters hybrid search. Give some tickets another \"set\" to hold them out.")
        weights[s] = best(others or tune_on)
    return weights


def weights_for(weights, ticket_set):
    return weights.get(ticket_set, weights.get("default"))


def rerank_tokens(question, ranked, article_chars, k):
    """Billing formula from the Native Reranking docs: query tokens x documents + all document tokens."""
    docs = ranked[:k]
    return (len(question) * len(docs) + sum(article_chars.get(d, 0) for d in docs)) / CHARS_PER_TOKEN


def score_ticket(kb, ticket, weights, args, article_chars, run_no):
    needed = set(ticket["needed"])
    row = {"id": ticket["id"], "run": run_no, "set": ticket["set"], "question": ticket["question"],
           "n_needed": len(needed)}
    for setup in ALL_SETUPS:
        ranked, ms = run(kb, build(setup, ticket["question"], args.k, weights, args.model))
        row.update({
            f"{setup}_recall20": recall_at(ranked, needed, 20),
            f"{setup}_recall5": recall_at(ranked, needed, 5),
            f"{setup}_mrr": reciprocal_rank(ranked, needed),
            f"{setup}_ndcg10": ndcg_at(ranked, needed, 10),
            f"{setup}_first_hit": first_hit(ranked, needed) or "",
            f"{setup}_ms": ms,
            f"{setup}_tokens": rerank_tokens(ticket["question"], ranked, article_chars, args.k) if setup.endswith("_rerank") else 0,
        })
    return row


def by_run(rows):
    """Split rows into one list per run, in run order."""
    runs = {}
    for r in rows:
        runs.setdefault(int(r["run"]), []).append(r)
    return [runs[n] for n in sorted(runs)]


def spread(out, name, per_run):
    out[f"{name}_mean"], out[f"{name}_min"], out[f"{name}_max"] = statistics.mean(per_run), min(per_run), max(per_run)


def summarize(rows, label, model):
    runs = by_run(rows)
    out = {"slice": label, "tickets": len({r["id"] for r in rows}), "runs": len(runs)}
    for s in ALL_SETUPS:
        for m in METRICS:
            spread(out, f"{s}_{m}", [statistics.mean(float(r[f"{s}_{m}"]) for r in group) for group in runs])
        latency = [float(r[f"{s}_ms"]) for r in rows]
        out[f"{s}_p50_ms"], out[f"{s}_p95_ms"] = percentile(latency, 50), percentile(latency, 95)
        if s.endswith("_rerank"):
            base = s.removesuffix("_rerank")
            added = [float(r[f"{s}_ms"]) - float(r[f"{base}_ms"]) for r in rows]
            out[f"{s}_added_p50_ms"], out[f"{s}_added_p95_ms"] = percentile(added, 50), percentile(added, 95)
            out[f"{s}_tokens"] = statistics.mean(float(r[f"{s}_tokens"]) for r in rows)
            out[f"{s}_cost_per_1k"] = out[f"{s}_tokens"] * 1000 / 1e6 * PRICE_PER_MILLION_TOKENS.get(model, 0.05)
            spread(out, f"{s}_made_better", [sum(made_better(r, base, s) for r in group) for group in runs])
            spread(out, f"{s}_made_worse", [sum(made_worse(r, base, s) for r in group) for group in runs])
    return out


def made_worse(row, before, after):
    """True if reranking pushed the first needed article down, or out of the results."""
    b, a = row[f"{before}_first_hit"], row[f"{after}_first_hit"]
    return b != "" and (a == "" or int(a) > int(b))


def made_better(row, before, after):
    """True if reranking pulled the first needed article up, or into the results."""
    b, a = row[f"{before}_first_hit"], row[f"{after}_first_hit"]
    return a != "" and (b == "" or int(a) < int(b))


def start_bucket(hit, k):
    """Where the first stage put the first needed article, before $rerank."""
    if hit == "":
        return "not in pool"
    hit = int(hit)
    return "1" if hit == 1 else "2-5" if hit <= 5 else f"6-{k}"


def rerank_effect(rows, label, k):
    """How $rerank changed tickets, split by where the first stage put the first needed article."""
    runs = by_run(rows)
    out = []
    for s in RERANK_SETUPS:
        base = s.removesuffix("_rerank")
        for start in ["all", "1", "2-5", f"6-{k}", "not in pool"]:
            picked = [[r for r in group if start == "all" or start_bucket(r[f"{base}_first_hit"], k) == start]
                      for group in runs]
            row = {"slice": label, "setup": s, "start": start}
            spread(row, "tickets", [len(group) for group in picked])
            spread(row, "made_better", [sum(made_better(r, base, s) for r in group) for group in picked])
            spread(row, "made_worse", [sum(made_worse(r, base, s) for r in group) for group in picked])
            del row["tickets_min"], row["tickets_max"]
            out.append(row)
    return out


def rank(row, setup):
    hit = row[f"{setup}_first_hit"]
    return int(hit) if hit != "" else None


SLOTS = {
    "headline": lambda r: 6 <= (rank(r, "vector") or 0) <= 20 and (rank(r, "vector_rerank") or 99) <= 3,
    "second_rerank": lambda r: 6 <= (rank(r, "vector") or 0) <= 20 and (rank(r, "vector_rerank") or 99) <= 3,
    "made_worse": lambda r: made_worse(r, "vector", "vector_rerank"),
    "hybrid": lambda r: ((rank(r, "keyword") or 99) <= 20 and rank(r, "vector") is None
                         and ((rank(r, "hybrid_equal") or 99) <= 10 or (rank(r, "hybrid") or 99) <= 10)),
    "paraphrase": lambda r: rank(r, "keyword") is None and (rank(r, "vector") or 99) <= 5,
}


def walkthrough_candidates(rows, tickets, kb):
    """Tickets that pass a slot's test in every run. Run walkthrough.py on the ones you like."""
    by_id = {t["id"]: t for t in tickets}
    per_ticket = {}
    for r in rows:
        if r["set"] != SYNTHETIC:
            per_ticket.setdefault(r["id"], []).append(r)
    out = []
    for slot, test in SLOTS.items():
        picked = []
        for tid, runs in per_ticket.items():
            runs = sorted(runs, key=lambda r: int(r["run"]))
            if not all(test(r) for r in runs):
                continue
            ticket = by_id[tid]
            ids = ticket["needed"]
            titles = {d["_id"]: d["title"] for d in kb.find({"_id": {"$in": ids}}, {"title": 1})}
            picked.append({"slot": slot, "set": ticket["set"], "ticket": ticket["ticket"], "question": runs[0]["question"],
                           "question_chars": len(runs[0]["question"]),
                           "needed_titles": " | ".join(titles.get(a, a) for a in ids),
                           **{f"{s} rank": "/".join(r[f"{s}_first_hit"] or "-" for r in runs) for s in ALL_SETUPS}})
        out += sorted(picked, key=lambda c: c["question_chars"])
    return out


def print_table(summary):
    print(f"\n{summary['slice']} ({summary['tickets']} tickets, {summary['runs']} runs; metrics are mean (min–max) over runs)")
    width = 22
    print(f"{'':<20}" + "".join(f"{LABELS[s]:>{width}}" for s in ALL_SETUPS))

    def ranged(fmt):
        return lambda m: f"{fmt.format(summary[m + '_mean'])} ({fmt.format(summary[m + '_min'])}–{fmt.format(summary[m + '_max'])})"

    single = lambda fmt: lambda m: fmt.format(summary[m])
    lines = [("Recall@20", "recall20", ranged("{:.3f}"), "recall20_mean"),
             ("Recall@5", "recall5", ranged("{:.3f}"), "recall5_mean"),
             ("MRR", "mrr", ranged("{:.3f}"), "mrr_mean"),
             ("nDCG@10", "ndcg10", ranged("{:.3f}"), "ndcg10_mean"),
             ("p50 ms", "p50_ms", single("{:.0f}"), "p50_ms"),
             ("p95 ms", "p95_ms", single("{:.0f}"), "p95_ms"),
             ("Rerank adds p50 ms", "added_p50_ms", single("{:.0f}"), "added_p50_ms"),
             ("Rerank adds p95 ms", "added_p95_ms", single("{:.0f}"), "added_p95_ms"),
             ("Rerank tokens", "tokens", single("{:,.0f}"), "tokens"),
             ("$ per 1k queries", "cost_per_1k", single("${:.2f}"), "cost_per_1k"),
             ("Made better", "made_better", ranged("{:.1f}"), "made_better_mean"),
             ("Made worse", "made_worse", ranged("{:.1f}"), "made_worse_mean")]
    for label, metric, show, key in lines:
        cells = [show(f"{s}_{metric}") if f"{s}_{key}" in summary else "-" for s in ALL_SETUPS]
        print(f"{label:<20}" + "".join(f"{c:>{width}}" for c in cells))


def print_effect(effect, k):
    label = effect[0]["slice"]
    print(f"\n{label}: $rerank effect by the first stage's rank of the first needed article (k={k}; mean over runs)")
    print(f"{'':<24}{'start':>13}{'tickets':>10}{'better':>10}{'worse':>10}")
    for r in effect:
        print(f"{LABELS[r['setup']]:<24}{r['start']:>13}{r['tickets_mean']:>10.1f}"
              f"{r['made_better_mean']:>10.1f}{r['made_worse_mean']:>10.1f}")


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None, kb=None, tickets=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickets", help="JSON Lines file with your own tickets (default: WixQA; format in data.py)")
    parser.add_argument("--sets", nargs="+",
                        help="sets to score (default: expertwritten simulated for WixQA, every set in your file)")
    parser.add_argument("--k", type=int, default=20, help="candidates per setup, and how many $rerank reorders")
    parser.add_argument("--model", default="rerank-3", help="use rerank-2.5 on Free or Flex clusters")
    parser.add_argument("--runs", type=int, default=3, help="independent passes over every ticket and setup")
    parser.add_argument("--warmup", type=int, default=10, help="run the first N tickets once and drop the results")
    parser.add_argument("--sample", type=int, help="only score N random tickets per set")
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)

    if kb is None:
        from data import collection
        kb = collection()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    # Hybrid weights are tuned on every set loaded here, whichever sets you score: all the sets in your
    # file, or for WixQA the expert-written and simulated tickets.
    if tickets is None:
        wixqa_sets = None if args.tickets else sorted(set(args.sets or []) | {"expertwritten", "simulated"})
        tickets = load_tickets(wixqa_sets, args.sample, args.tickets)
    sets = args.sets or list(dict.fromkeys(t["set"] for t in tickets))
    missing = [s for s in sets if s not in {t["set"] for t in tickets}]
    if missing:
        raise SystemExit(f"No tickets in set {', '.join(missing)}.")
    weights_file = out / "weights.json"
    if weights_file.exists():
        weights = {s: tuple(w) for s, w in json.loads(weights_file.read_text()).items()}
    else:
        print("Tuning hybrid weights...")
        weights = tune_weights(kb, tickets, args.k)
        weights_file.write_text(json.dumps(weights, indent=2))
    print("Hybrid weights (keyword, vector):", weights)

    article_chars = {d["_id"]: len(d.get("title", "")) + len(d.get("contents", ""))
                     for d in kb.find({}, {"title": 1, "contents": 1})}

    # Score every (ticket, run), appending to per_ticket.csv so the run can resume.
    to_score = [t for t in tickets if t["set"] in sets]
    per_ticket = out / "per_ticket.csv"
    done = {}
    if per_ticket.exists():
        with open(per_ticket) as f:
            done = {(r["id"], int(r["run"])): r for r in csv.DictReader(f)}
    remaining = [(n, t) for n in range(1, args.runs + 1) for t in to_score if (t["id"], n) not in done]
    if remaining and args.warmup:
        for ticket in to_score[:args.warmup]:
            for setup in ALL_SETUPS:
                run(kb, build(setup, ticket["question"], args.k, weights_for(weights, ticket["set"]), args.model))
        print(f"Warm-up: dropped {min(args.warmup, len(to_score)) * len(ALL_SETUPS)} queries")
    print(f"Scoring {len(remaining)} ticket runs ({len(done)} already done)")
    for n, (run_no, ticket) in enumerate(remaining, 1):
        row = score_ticket(kb, ticket, weights_for(weights, ticket["set"]), args, article_chars, run_no)
        new_file = not per_ticket.exists()
        with open(per_ticket, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        done[(ticket["id"], run_no)] = {k: str(v) for k, v in row.items()}
        if n % 50 == 0:
            print(f"  {n}/{len(remaining)}")

    rows = [done[(t["id"], n)] for n in range(1, args.runs + 1) for t in to_score]
    slices = [(s, [r for r in rows if r["set"] == s]) for s in sets]
    real = [r for r in rows if r["set"] != SYNTHETIC]
    slices += [("one article needed", [r for r in real if r["n_needed"] == "1"]),
               ("several articles needed", [r for r in real if r["n_needed"] != "1"])]
    summaries = [summarize(group, label, args.model) for label, group in slices if group]
    write_csv(out / "summary.csv", summaries)
    effects = [rerank_effect(group, label, args.k) for label, group in slices if group and label in sets]
    if effects:
        write_csv(out / "rerank_effect.csv", [r for e in effects for r in e])
    candidates = walkthrough_candidates(rows, to_score, kb)
    if candidates:
        write_csv(out / "walkthrough_candidates.csv", candidates)
    for s in summaries:
        print_table(s)
    for e in effects:
        print_effect(e, args.k)
    print(f"\nSaved summary.csv, rerank_effect.csv, per_ticket.csv and walkthrough_candidates.csv in {out}/")
    return summaries


if __name__ == "__main__":
    main()
