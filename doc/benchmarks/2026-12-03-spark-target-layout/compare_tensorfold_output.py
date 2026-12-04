"""Compare independent target output and native greedy receipts."""

import argparse
import hashlib
import json
from pathlib import Path
from os.path import commonprefix


def bytelevel_decode(tokenizer: dict, tokens: list[int]) -> str:
    if tokenizer["decoder"]["type"] != "ByteLevel":
        raise ValueError("The frozen GLM tokenizer must use a ByteLevel decoder")
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    hidden = [value for value in range(256) if value not in visible]
    decoder = {chr(value): value for value in visible}
    decoder.update({chr(256 + index): value for index, value in enumerate(hidden)})
    vocab = {value: key for key, value in tokenizer["model"]["vocab"].items()}
    vocab.update({item["id"]: item["content"] for item in tokenizer["added_tokens"]})
    payload = b"".join(bytes(decoder[c] for c in vocab[token]) for token in tokens)
    return payload.decode("utf-8", errors="replace")


def compare(golden: Path, control: Path, tokenizer_file: Path) -> None:
    tokenizer = json.loads(tokenizer_file.read_text())
    for workload in ("code", "math"):
        native = json.loads((golden / f"{workload}-1.json").read_text())
        reference = json.loads((control / f"{workload}-1.json").read_text())
        tokens = native["token_ids"]
        expected = reference["usage"]["completion_tokens"]
        assert len(tokens) == expected == 160
        tf_sha = reference["tensorfold"]["token_sha"]
        native_sha = hashlib.sha256(",".join(map(str, tokens)).encode()).hexdigest()[:12]
        native_text = bytelevel_decode(tokenizer, tokens)
        reply = reference["choices"][0]["message"]
        tf_text = (reply.get("reasoning_content") or "") + (reply.get("content") or "")
        assert native_text and tf_text
        prefix = commonprefix([native_text, tf_text])
        print(
            f"{workload} native_token_sha={native_sha} reference_token_sha={tf_sha} "
            f"same_token_sha={int(native_sha == tf_sha)} "
            f"shared_text_prefix_characters={len(prefix)} "
            f"native_characters={len(native_text)} reference_characters={len(tf_text)}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_receipts", type=Path)
    parser.add_argument("reference_receipts", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    compare(args.native_receipts, args.reference_receipts, args.tokenizer)
