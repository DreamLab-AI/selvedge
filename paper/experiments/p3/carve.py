"""Protocol 3 data carve: attacker-train, attacker-val and generic-fresh dev from unused wikitext articles.

Rebuilds the article list and seeded order of ``data/prepare.py``'s generic splits, asserts that the first
articles of that order reproduce ``G/article_ids.json`` exactly (calib, run-in, dev, confirm), then takes the
next articles in the same order, skipping any whose fingerprint is already used, for the three new splits.
Windows are cut exactly as for G (256 Qwen3 tokens, tail discarded). Articles after the carve are not
tokenised or written: they are reserved for Protocol 4. Output goes to ``$G2B_DATA/P3``; a receipt with
each file's SHA-256 goes to ``receipts/Protocol-3-data-carve.json``. Refuses to overwrite existing files."""
from __future__ import annotations
import hashlib, json, os, random, re, sys
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

SEED = 20261130                                  # data/prepare.py
WIKI = ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3")
QWEN = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")
CARVE = (("attacker-train", 400), ("attacker-val", 100), ("generic-fresh-dev", 30))
HERE = Path(__file__).resolve().parent
fp = lambda doc: hashlib.sha1(doc[:200].encode()).hexdigest()[:12]


def main():
    data = Path(os.environ["G2B_DATA"])
    out = data / "P3"
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} already holds files; refusing to re-carve")
    tok = AutoTokenizer.from_pretrained(QWEN[0], revision=QWEN[1])
    ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    paths = [hf_hub_download(WIKI[0], f"wikitext-103-raw-v1/train-0000{i}-of-00002.parquet",
                             repo_type="dataset", revision=WIKI[1]) for i in (0, 1)]
    lines = pd.concat([pd.read_parquet(p) for p in paths]).text.tolist()
    docs, cur = [], []
    for ln in lines:
        if re.fullmatch(r" = [^=].* = \n", ln) and cur:
            docs.append("".join(cur)); cur = []
        cur.append(ln)
    docs.append("".join(cur))
    docs = [d for d in docs if len(d) > 2000]
    order = list(range(len(docs)))
    random.Random(SEED).shuffle(order)

    used = json.loads((data / "G" / "article_ids.json").read_text())
    prior = [f for k in ("calib", "runin", "dev", "confirm") for f in used[k]]
    head = [fp(docs[i]) for i in order[:len(prior)]]
    assert head == prior, "seeded article order does not reproduce G/article_ids.json"
    taken = set(prior)

    out.mkdir(parents=True, exist_ok=True)
    pos = len(prior)
    receipt = {"schema": "wsp.protocol3.data-carve/1", "source": list(WIKI), "tokenizer": list(QWEN),
               "seed": SEED, "articles_available": len(docs), "prior_articles_verified": len(prior),
               "splits": {}}
    for name, n_art in CARVE:
        rows, fps, ntot = [], [], 0
        while len(fps) < n_art:
            di = order[pos]; pos += 1
            f = fp(docs[di])
            if f in taken:
                continue
            taken.add(f); fps.append(f)
            text = docs[di]
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            off, n = enc["offset_mapping"], len(enc["input_ids"])
            for a in range(0, n - 255, 256):
                w = text[off[a][0]: off[a + 255][1]]
                k = ntok(w)
                if k <= 256:
                    rows.append({"text": w}); ntot += k
        path = out / f"{name}.jsonl"
        with open(path, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        receipt["splits"][name] = {"articles": n_art, "windows": len(rows), "tokens": ntot,
                                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                   "article_ids_sha256": hashlib.sha256(json.dumps(fps).encode()).hexdigest()}
        (out / f"{name}.article_ids.json").write_text(json.dumps(fps))
    receipt["order_position_after_carve"] = pos
    receipt["reserved_for_protocol4"] = len(docs) - pos
    rp = HERE.parent / "receipts" / "Protocol-3-data-carve.json"
    rp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
