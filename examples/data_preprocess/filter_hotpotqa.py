from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter HotpotQA RL parquet files by prompt token length.")
    parser.add_argument("--input-dir", required=True, help="Directory with train.parquet / validation.parquet.")
    parser.add_argument("--output-dir", required=True, help="Destination directory for filtered parquet files.")
    parser.add_argument("--tokenizer-name", required=True, help="Tokenizer used to estimate prompt length.")
    parser.add_argument("--splits", nargs="+", default=["train", "validation"], help="Splits to filter.")
    parser.add_argument("--max-tokens", type=int, required=True, help="Maximum prompt token length.")
    return parser.parse_args()


def _prompt_to_text(tokenizer, prompt: list[dict]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=False)
        except Exception:
            pass
    return "\n".join(str(message.get("content", "")) for message in prompt)


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        dataframe = pd.read_parquet(input_dir / f"{split}.parquet")
        token_lengths = []
        keep_mask = []
        for prompt in tqdm(dataframe["prompt"], desc=f"filter-{split}"):
            prompt_text = _prompt_to_text(tokenizer=tokenizer, prompt=prompt)
            token_length = len(tokenizer.encode(prompt_text, add_special_tokens=False))
            token_lengths.append(token_length)
            keep_mask.append(token_length <= args.max_tokens)
        filtered = dataframe.loc[keep_mask].copy()
        filtered["token_length"] = [length for length, keep in zip(token_lengths, keep_mask, strict=False) if keep]
        filtered.to_parquet(output_dir / f"{split}.parquet", index=False)


if __name__ == "__main__":
    main()

