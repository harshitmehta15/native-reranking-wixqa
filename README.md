# Vector search and Native Reranking on real support tickets

Companion code for the blog "Before vs After: What Hybrid Search and Native Reranking Change for a Support Chatbot".

## What it does

It loads the Wix Help Center from [WixQA](https://huggingface.co/datasets/Wix/WixQA) into Atlas and compares six ways to retrieve articles for a support chatbot: keyword, vector and hybrid search, each with and without `$rerank`. Hybrid search with equal weights (1:1) is scored too, with and without `$rerank`, for reference. For every setup it measures retrieval quality, latency and reranking cost, and it can show the chatbot's reply for any ticket.

## What you need

* An Atlas cluster on MongoDB 9.0 or later, M10 or larger. On Free or Flex clusters, add `--model rerank-2.5`.
* Native Reranking turned on in Project Settings.
* Python 3.9 or later.
* The synchronous PyMongo driver (`pymongo` 4.10 or later, `MongoClient`), installed from `requirements.txt`.
* An Anthropic or OpenAI API key, only for the chatbot replies. Loading the data and running `evaluate.py` don't call an LLM.

Vector search uses Automated Embedding. Atlas embeds the articles and the questions with a Voyage AI model, so there is no embedding code here.

## Run it

```
pip install -r requirements.txt
cp .env.example .env          # then put your MONGODB_URI in .env

python load_data.py           # load 6,221 articles and build both indexes
python evaluate.py            # score every setup on 400 real and simulated tickets, 3 runs
python walkthrough.py 113 139 25  # show tickets going through each setup
```

Every script loads `.env` at startup. `.env` is git-ignored. A variable already exported in your shell overrides the one in `.env`. Get `MONGODB_URI` from Atlas: **Connect** > **Drivers** > **Python**, with your database user's password filled in, in single quotes.

## Options

* `--runs 3`: independent passes over every ticket and setup. Metrics are reported as mean (min–max) across runs.
* `--warmup 10`: run every setup on the first 10 tickets first and drop the results, so cold caches don't land in the latency numbers.
* `--k 50 --out results_k50`: rerank 50 candidates instead of 20. Copy `results/weights.json` into `results_k50/` first to reuse the tuned weights.
* `--sample 20 --runs 1`: a quick test before the full run.
* `--sets synthetic --runs 1`: also score the 6,221 LLM-written questions. This is a much larger run, so check your free rerank tokens first.

`python test_offline.py` checks everything with a fake collection, no Atlas needed.

## Outputs

`evaluate.py` prints a table per set of tickets and saves these files in `results/`:

* `summary.csv`: Recall@20, Recall@5, MRR and nDCG@10 (mean, min and max across runs), p50 and p95 latency, how much latency `$rerank` adds (p50 and p95), rerank tokens per query, cost per 1,000 queries, and how many tickets reranking made better and worse.
* `rerank_effect.csv`: made better and made worse, split by where the first stage put the first needed article (rank 1, 2–5, 6–k, or not in the pool).
* `per_ticket.csv`: one row per ticket and run.
* `walkthrough_candidates.csv`: expert-written tickets that show an effect in every run, for example vector search with the answer at rank 6–20 and `$rerank` moving it into the top 3.
* `weights.json`: the hybrid weights picked during tuning. The weights for expert-written tickets are tuned on simulated tickets, and the other way round.
* `replies/`: chatbot replies from `walkthrough.py --replies`, one `ticket_N.jsonl` per ticket.

The rerank token count is an estimate using the billing formula in the docs. Check the real number on the Native Reranking Usage page in Atlas.

## Chatbot replies

Add `--replies` to `walkthrough.py` to generate the chatbot's answer for each setup. This is the only step that calls an LLM. Set the key for the provider you use in `.env`:

| `LLM_PROVIDER` | Key | Default `CHAT_MODEL` | Settings |
| --- | --- | --- | --- |
| `anthropic` (default) | `ANTHROPIC_API_KEY` | `claude-haiku-5-5` | thinking off, `max_tokens` 1,000 |
| `openai` | `OPENAI_API_KEY` | `gpt-6-luna` | `reasoning_effort` none, temperature 0 |

Reasoning is off on both, so the model can't reason its way around weak articles and hide the retrieval differences being measured. Claude models don't accept a temperature setting, so replies can vary between runs. Every reply is appended to `results/replies/ticket_N.jsonl` with the setup, provider, model, hybrid weights, the five article titles the chatbot read, and a timestamp. Quote replies from those files rather than from a fresh run.

## Files

* `pipelines.py`: the aggregation pipelines. Start here.
* `load_data.py`: loads the articles and creates the `kb_text` and `kb_vector` indexes.
* `evaluate.py`: tunes the hybrid weights, scores every ticket and writes the results.
* `walkthrough.py`: prints one ticket's results for each setup, with optional chatbot replies.
* `chatbot.py`: the chatbot, which answers from the top 5 articles with Claude or OpenAI (`LLM_PROVIDER`).
* `metrics.py`: Recall, MRR and nDCG.
* `test_offline.py`: offline checks with a fake collection.

WixQA is released by Wix under the MIT license. Paper: https://arxiv.org/abs/2505.08643
