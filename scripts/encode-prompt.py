#!/usr/bin/env python3
"""STAGE 18 — encode a real prompt to DeepSeek-R1-Distill-Qwen-1.5B token ids.

Uses the model's own tokenizer.json (HF tokenizers byte-level BPE): the
GPT-4-style regex pre-tokenization, the byte-to-unicode mapping, and the
merges-rank BPE loop. Prints the id sequence that `zeolite prompt-real`
consumes (hard-coded there with this script as the derivation record).
"""
import json
import re
import sys

# Python's `re` lacks \p{L}; the prompts here are plain ASCII words, so the
# GPT-4 pattern's ASCII restriction suffices (word-with-optional-leading-
# space, 1-3 digits, punctuation run, whitespace).
PAT = re.compile(r" ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+")


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


B2U = bytes_to_unicode()


def bpe(word, ranks):
    parts = list(word)
    while len(parts) > 1:
        best = min(
            (ranks.get((parts[i], parts[i + 1]), 1 << 60), i) for i in range(len(parts) - 1)
        )
        if best[0] == 1 << 60:
            break
        _, i = best
        parts = parts[:i] + [parts[i] + parts[i + 1]] + parts[i + 2 :]
    return parts


def encode(text, tokenizer):
    m = tokenizer["model"]
    merges = m["merges"]
    ranks = {
        tuple(s.split(" ")): r for r, s in enumerate(merges)
    }
    vocab = m["vocab"]
    added = {a["content"]: a["id"] for a in tokenizer["added_tokens"]}
    ids = []
    for piece in PAT.findall(text):
        if piece in added:
            ids.append(added[piece])
            continue
        word = [B2U[b] for b in piece.encode("utf-8")]
        for tok in bpe(word, ranks):
            ids.append(vocab[tok])
    return ids


def main():
    tok = json.load(open(sys.argv[1]))
    for prompt in sys.argv[2:]:
        ids = encode(prompt, tok)
        print(repr(prompt), "->", ids)


if __name__ == "__main__":
    main()
