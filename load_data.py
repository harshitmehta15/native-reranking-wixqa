"""Load the articles into Atlas and build both search indexes.

By default it loads the Wix Help Center (6,221 articles from WixQA) into wixqa.kb_articles. To load your
own articles, set MONGODB_DB and MONGODB_COLLECTION in .env and pass a JSON Lines file, one article per line:
  {"id": "a-17", "title": "Resetting your password", "contents": "To reset your password, ..."}
id and contents are required, title is optional. Ticket article_ids must use the same ids.

The vector index uses Automated Embedding, so Atlas embeds every article with a Voyage AI model
and keeps the embeddings in sync. There is no embedding code in this project.

Usage:
  python load_data.py                              # WixQA
  python load_data.py --articles my_articles.jsonl # your own articles
  python load_data.py --replace                    # delete what's in the collection and load again
"""
import argparse
import time
from urllib.parse import urlparse

from dotenv import load_dotenv
from pymongo.operations import SearchIndexModel

load_dotenv()  # reads .env; variables already set in the shell take precedence

from data import collection, read_jsonl  # noqa: E402
from pipelines import TEXT_INDEX, VECTOR_INDEX  # noqa: E402

EMBED_MODEL = "voyage-4-large"


def title_from_url(url):
    """WixQA articles have no title field, but each URL ends in a readable slug."""
    slug = urlparse(url).path.rstrip("/").split("/")[-1]
    return slug.replace("-", " ").strip().capitalize()


def wixqa_articles():
    from datasets import load_dataset
    corpus = load_dataset("Wix/WixQA", "wix_kb_corpus", split="train")
    return [{"_id": row["id"], "title": title_from_url(row["url"]),
             "url": row["url"], "contents": row["contents"] or ""} for row in corpus]


def file_articles(path):
    return [{"_id": str(row["id"]), "title": row.get("title") or "", "contents": row["contents"] or ""}
            for row in read_jsonl(path, ["id", "contents"])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--articles", help="JSON Lines file with your own articles (default: WixQA)")
    parser.add_argument("--replace", action="store_true", help="delete the documents already in the collection first")
    args = parser.parse_args()

    kb = collection()
    existing_docs = kb.estimated_document_count()
    if existing_docs and not args.replace:
        raise SystemExit(f"{kb.full_name} already has {existing_docs:,} documents. "
                         "Rerun with --replace to delete them and load again, or set MONGODB_COLLECTION to a new collection.")

    # $rerank fails if a field in its path is missing, so every article gets a title and contents.
    articles = file_articles(args.articles) if args.articles else wixqa_articles()
    kb.delete_many({})
    kb.insert_many(articles)
    print(f"Loaded {len(articles):,} articles into {kb.full_name}")

    existing = {index["name"] for index in kb.list_search_indexes()}
    if TEXT_INDEX not in existing:
        kb.create_search_index(SearchIndexModel(name=TEXT_INDEX, type="search", definition={
            "mappings": {"dynamic": False, "fields": {
                "title": {"type": "string", "analyzer": "lucene.english"},
                "contents": {"type": "string", "analyzer": "lucene.english"},
            }},
        }))
    if VECTOR_INDEX not in existing:
        kb.create_search_index(SearchIndexModel(name=VECTOR_INDEX, type="vectorSearch", definition={
            "fields": [{"type": "autoEmbed", "modality": "text", "path": "contents", "model": EMBED_MODEL}],
        }))

    print(f"Waiting for both indexes to be ready. Embedding {len(articles):,} articles takes a while.")
    while True:
        ready = {index["name"]: index.get("queryable", False) for index in kb.list_search_indexes()}
        if ready.get(TEXT_INDEX) and ready.get(VECTOR_INDEX):
            break
        print("  ", ready)
        time.sleep(30)
    print("Ready. Next: python evaluate.py" + (" --tickets <your tickets file>" if args.articles else ""))


if __name__ == "__main__":
    main()
