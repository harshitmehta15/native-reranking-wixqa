"""Load the Wix Help Center (6,221 articles from WixQA) into Atlas and build both search indexes.

The vector index uses Automated Embedding, so Atlas embeds every article with a Voyage AI model
and keeps the embeddings in sync. There is no embedding code in this project.

Usage: copy .env.example to .env, fill in MONGODB_URI, then python load_data.py
"""
import os
import time
from urllib.parse import urlparse

from datasets import load_dataset
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.operations import SearchIndexModel

load_dotenv()  # reads .env; variables already set in the shell take precedence

EMBED_MODEL = "voyage-4-large"


def title_from_url(url):
    """WixQA articles have no title field, but each URL ends in a readable slug."""
    slug = urlparse(url).path.rstrip("/").split("/")[-1]
    return slug.replace("-", " ").strip().capitalize()


def main():
    kb = MongoClient(os.environ["MONGODB_URI"])["wixqa"]["kb_articles"]
    corpus = load_dataset("Wix/WixQA", "wix_kb_corpus", split="train")

    # $rerank fails if a field in its path is missing, so every article gets a title and contents.
    articles = [{"_id": row["id"], "title": title_from_url(row["url"]),
                 "url": row["url"], "contents": row["contents"] or ""} for row in corpus]
    kb.delete_many({})
    kb.insert_many(articles)
    print(f"Loaded {len(articles)} articles into wixqa.kb_articles")

    existing = {index["name"] for index in kb.list_search_indexes()}
    if "kb_text" not in existing:
        kb.create_search_index(SearchIndexModel(name="kb_text", type="search", definition={
            "mappings": {"dynamic": False, "fields": {
                "title": {"type": "string", "analyzer": "lucene.english"},
                "contents": {"type": "string", "analyzer": "lucene.english"},
            }},
        }))
    if "kb_vector" not in existing:
        kb.create_search_index(SearchIndexModel(name="kb_vector", type="vectorSearch", definition={
            "fields": [{"type": "autoEmbed", "modality": "text", "path": "contents", "model": EMBED_MODEL}],
        }))

    print("Waiting for both indexes to be ready. Embedding 6,221 articles takes a while.")
    while True:
        ready = {index["name"]: index.get("queryable", False) for index in kb.list_search_indexes()}
        if ready.get("kb_text") and ready.get("kb_vector"):
            break
        print("  ", ready)
        time.sleep(30)
    print("Ready. Next: python evaluate.py")


if __name__ == "__main__":
    main()
