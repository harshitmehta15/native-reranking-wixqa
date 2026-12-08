# Native Reranking on real support tickets

Companion code for the blog "Before vs After: What Native Reranking Changes for a Support Chatbot".

It compares six ways to retrieve help articles for a support chatbot on MongoDB Atlas: keyword search (`$search`), vector search (`$vectorSearch`) and hybrid search (`$rankFusion`), each with and without Native Reranking (`$rerank`). Hybrid search with equal weights is scored too, for reference. For every setup it measures retrieval quality, latency and reranking cost, and it can show what a chatbot replies when it reads each setup's top five articles.

It runs on [WixQA](https://huggingface.co/datasets/Wix/WixQA) out of the box: 6,221 Wix Help Center articles and 400 real and simulated support tickets, each tagged with the articles that answer it. You can also run it on your own articles and tickets.

## What you need

* A MongoDB Atlas cluster on MongoDB 9.0 or later, M10 or larger. `rerank-3` is in Preview and needs a dedicated cluster. On a Free or Flex cluster, add `--model rerank-2.5`.
* Native Reranking turned on in **Project Settings**.
* Python 3.9 or later.
* An Anthropic or OpenAI API key, only for the chatbot replies. Loading data and running `evaluate.py` don't call an LLM.

Vector search uses Automated Embedding, so Atlas embeds the articles and the questions with a Voyage AI model (`voyage-4-large`). There is no embedding code in this repo.

## Quick start (WixQA)

```
git clone https://github.com/harshitmehta15/native-reranking-wixqa
cd native-reranking-wixqa
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your MONGODB_URI in .env

python load_data.py                      # load 6,221 articles into wixqa.kb_articles, build both indexes
python evaluate.py --sample 20 --runs 1  # quick check on 20 tickets per set
python evaluate.py                       # the full run: 400 tickets, 3 runs
python walkthrough.py 139 --replies      # one ticket through every setup, with chatbot replies
```

Get `MONGODB_URI` from Atlas: **Connect** > **Drivers** > **Python**, with your database user's password filled in, in single quotes. The user needs read and write access to the database you load into, and your IP must be on the cluster's access list. Every script loads `.env` at startup, and `.env` is git-ignored. A variable already exported in your shell wins over `.env`.

`python test_offline.py` checks everything against a fake collection, with no Atlas or API key.

## Reproduce the article

This is the exact setup behind the numbers in the blog.

**Cluster**
* Atlas M10 (2 vCPUs, 2 GB RAM), MongoDB 9.0, AWS eu-west-1, no dedicated Search Nodes. Search and Vector Search run on the cluster's own nodes.
* Native Reranking enabled in Project Settings. Model `rerank-3`, `numDocsToRerank` equal to the number of candidates.
* Client: a laptop on home internet, 5.6 ms median round trip to the cluster. Latencies in the results include that round trip.

**Indexes** (created by `load_data.py`)
* `kb_text`: MongoDB Search on `title` and `contents`, `lucene.english` analyzer, static mappings.
* `kb_vector`: Vector Search with Automated Embedding on `contents`, model `voyage-4-large`.
* Articles have no title in WixQA, so `load_data.py` makes one from the URL slug.

**Runs**

```
python load_data.py
python evaluate.py --runs 3 --warmup 10

mkdir results_k50 && cp results/weights.json results_k50/
python evaluate.py --k 50 --runs 1 --warmup 10 --out results_k50

python walkthrough.py 139 25 105 --replies
```

| Step | Time | `$rerank` calls | Rerank tokens |
| --- | --- | --- | --- |
| Hybrid weight tuning (2,800 hybrid queries, no `$rerank`) | ~12 min | 0 | 0 |
| k=20, 3 runs × 400 tickets × 8 setups | ~53 min | 4,840 | ~63M |
| k=50, 1 run | ~25 min | ~1,650 | ~53M |
| Walkthrough (3 tickets) | ~1 min | 9 | <1M |

Token counts are characters ÷ 4 estimates (what `evaluate.py` prints), corrected by a measurement: `explain` with `executionStats` reports `totalTokens` for each `$rerank` stage, and on 10 vector + `$rerank` queries it came in about 20% below the estimate. Every Atlas organization gets 200M free rerank tokens, once, so a full reproduction uses most of them. Embedding the articles with Automated Embedding is billed separately, at $0.12 per million tokens for `voyage-4-large`, with its own 200M free tokens per model.

**Rate limit at 50 candidates.** At k=50 each reranked query reads about 33,000 tokens. The docs list 4,000,000 tokens per minute for `rerank-3`, but this project got HTTP 429 at 2,000,000 tokens per minute, the limit the error message reported for it. Limits depend on your usage tier, so check yours on the [Native Reranking rate limits](https://www.mongodb.com/docs/vector-search/query/native-reranking/managing/) page and in the Atlas UI. If you hit the limit, wait a minute and rerun the same command: finished tickets are saved, so it resumes where it stopped. Add `--warmup 0` on resumes so the warm-up doesn't spend tokens again.

**Expected results**

Tuned hybrid weights (keyword, vector): expert-written tickets (1.0, 1.05), simulated tickets (1.0, 1.3). Tuning reruns hybrid search, which isn't perfectly deterministic, so a fresh tuning run may pick a different weight. To use exactly the article's weights and skip the 12-minute tuning, create `results/weights.json` before the first run:

```
{"expertwritten": [1.0, 1.05], "simulated": [1.0, 1.3], "default": [1.0, 1.3]}
```

Expert-written tickets (200), k=20, mean of 3 runs:

| Setup | Recall@20 | Recall@5 | MRR | nDCG@10 |
| --- | --- | --- | --- | --- |
| Keyword | 0.772 | 0.572 | 0.479 | 0.503 |
| Keyword + `$rerank` | 0.772 | 0.747 | 0.703 | 0.690 |
| Vector | 0.951 | 0.765 | 0.646 | 0.672 |
| Vector + `$rerank` | 0.951 | 0.875 | 0.771 | 0.787 |
| Hybrid | 0.941 | 0.756 | 0.629 | 0.661 |
| Hybrid + `$rerank` | 0.941 | 0.881 | 0.770 | 0.786 |

Vector search isn't perfectly deterministic, so expect small differences. The three runs never differed by more than 0.008 on any metric. `$rerank` added about 265 ms at p50 and 490 ms at p95. The walkthrough tickets above are the ones the blog uses: 139 (the main before and after), 25 (where `$rerank` made it worse) and 105 (a paraphrase: keyword search misses the article, vector search finds it).

## Use your own data

You need two JSON Lines files, one record per line.

**Articles** (`my_articles.jsonl`): `id` and `contents` are required, `title` is optional. Atlas embeds `contents`. Keyword search and `$rerank` read `title` and `contents`.

```
{"id": "a-17", "title": "Resetting your password", "contents": "To reset your password, open Settings and ..."}
```

**Tickets** (`my_tickets.jsonl`): `id`, `question` and `article_ids` are required. `article_ids` are the ids of the articles that answer the ticket, as they appear in your articles file. `answer` (a reference answer, shown by `walkthrough.py`) and `set` are optional.

```
{"id": "1042", "question": "I can't log in after changing my email", "article_ids": ["a-17", "a-230"], "set": "real"}
```

Then point `.env` at a new collection, so WixQA and your data don't mix:

```
MONGODB_DB=support
MONGODB_COLLECTION=articles
PRODUCT_NAME=Acme        # the product the chatbot supports, used in its prompt
```

And run the same scripts with your files:

```
python load_data.py --articles my_articles.jsonl
python evaluate.py --tickets my_tickets.jsonl --sample 20 --runs 1
python evaluate.py --tickets my_tickets.jsonl
python walkthrough.py 1042 --tickets my_tickets.jsonl --replies
```

Things to know:

* **Hold some tickets out for tuning.** Hybrid weights for each `set` are tuned on your other sets, so no ticket is scored with weights it helped pick. If every ticket is in one set, the weights are tuned on the same tickets they're scored on, which flatters hybrid search, and `evaluate.py` warns about it. Splitting your tickets into two sets (for example `"a"` and `"b"`) is enough.
* **A set named `synthetic`** is treated like WixQA's LLM-written questions: scored, but never used to tune weights or pick walkthrough tickets. Use it for questions you generated from the articles.
* **How many tickets.** A few hundred tickets with known answers gives stable averages. Start with `--sample 20 --runs 1` to check that ids match before you spend rerank tokens: if Recall@20 is 0 everywhere, your `article_ids` don't match your article `id`s.
* **Cost.** Each ticket runs four `$rerank` setups per run. Rerank tokens per query are roughly the question's tokens × candidates plus the tokens of every candidate article, so long articles cost more. `evaluate.py` prints an estimate per setup.
* **`load_data.py` won't overwrite a collection that has documents.** Add `--replace` to delete them and load again.
* **Already have a collection?** Set `MONGODB_DB` and `MONGODB_COLLECTION` to it and skip `load_data.py`. Your documents need `title` and `contents` fields and the two indexes from `load_data.py`. If your fields or index names differ, change them in `pipelines.py`.

## Options

* `--runs 3`: independent passes over every ticket and setup. Metrics are reported as mean (min–max) across runs.
* `--warmup 10`: run every setup on the first 10 tickets and drop the results, so cold caches don't land in the latency numbers.
* `--k 50 --out results_k50`: rerank 50 candidates instead of 20. Copy `results/weights.json` into the new folder first to reuse the tuned weights.
* `--sample 20`: score 20 random tickets per set.
* `--sets synthetic`: score WixQA's 6,221 LLM-written questions too. This is a much larger run, so check your free rerank tokens first. With your own data, `--sets` picks which of your sets to score.
* `--model rerank-2.5`: a different reranker, for Free and Flex clusters.

## Outputs

`evaluate.py` prints a table per set of tickets and saves these files in `results/` (or `--out`):

* `summary.csv`: Recall@20, Recall@5, MRR and nDCG@10 (mean, min and max across runs), p50 and p95 latency, how much latency `$rerank` adds, rerank tokens per query, cost per 1,000 queries, and how many tickets reranking made better and worse.
* `rerank_effect.csv`: made better and made worse, split by where the first stage put the first needed article (rank 1, 2–5, 6–k, or not in the pool).
* `per_ticket.csv`: one row per ticket and run. The run resumes from this file if it's interrupted.
* `walkthrough_candidates.csv`: tickets that show an effect in every run, for example vector search with the answer at rank 6–20 and `$rerank` moving it into the top 3.
* `weights.json`: the tuned hybrid weights. If it exists, it's reused. Delete it to tune again.
* `replies/`: chatbot replies from `walkthrough.py --replies`, one `ticket_<id>.jsonl` per ticket.

## Chatbot replies

`walkthrough.py --replies` generates the chatbot's answer for each setup. It's the only step that calls an LLM. Set the key for the provider you use in `.env`:

| `LLM_PROVIDER` | Key | Default `CHAT_MODEL` | Settings |
| --- | --- | --- | --- |
| `anthropic` (default) | `ANTHROPIC_API_KEY` | `claude-haiku-5-5` | thinking off, `max_tokens` 1,000 |
| `openai` | `OPENAI_API_KEY` | `gpt-6-luna` | `reasoning_effort` none, temperature 0 |

Reasoning is off on both, so the model can't reason its way around weak articles and hide the retrieval differences being measured. Claude models don't accept a temperature setting, so replies vary between runs. Every reply is appended to `results/replies/ticket_<id>.jsonl` with the setup, provider, model, hybrid weights and the five article titles the chatbot read.

## Files

* `pipelines.py`: the aggregation pipelines for every setup. Start here.
* `data.py`: where the articles and tickets come from (WixQA or your files), and the ticket file format.
* `load_data.py`: loads the articles and creates the `kb_text` and `kb_vector` indexes.
* `evaluate.py`: tunes the hybrid weights, scores every ticket and writes the results.
* `walkthrough.py`: prints one ticket's results for each setup, with optional chatbot replies.
* `chatbot.py`: the chatbot, which answers from the top 5 articles with Claude or OpenAI.
* `metrics.py`: Recall, MRR and nDCG.
* `test_offline.py`: offline checks with a fake collection.

## License

Copyright 2026 Harshit Mehta. Licensed under the [Apache License 2.0](LICENSE).

WixQA is released by Wix under the MIT license ([paper](https://arxiv.org/abs/2505.08643)). This repo downloads it from Hugging Face and doesn't redistribute it.
