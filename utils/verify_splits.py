import json
from pathlib import Path

splits = {}
for name in ["train.jsonl", "val.jsonl", "test.jsonl"]:
    path = Path("data/final") / name
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            ids.add(rec["article_id"])
    splits[name] = ids
    print(f"{name}: {len(ids)} unique article_ids")

# Check all pairs for overlap
for a in splits:
    for b in splits:
        if a >= b:
            continue
        overlap = splits[a] & splits[b]
        if overlap:
            print(f"[ERROR] Overlap between {a} and {b}: {overlap}")
        else:
            print(f"[OK] No overlap between {a} and {b}")

total = sum(len(ids) for ids in splits.values())
union = set().union(*splits.values())
print(f"\nTotal across splits: {total}")
print(f"Unique across union: {len(union)}")
if total == len(union):
    print("[OK] All splits are disjoint and together cover all articles")