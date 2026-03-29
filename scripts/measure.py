#!/usr/bin/env python3
"""
cognitive-boundary-meter
用 MLX + Qwen2.5-14B 計算文本困惑度（PPL），量化認知邊界距離

用法：
  python3 measure.py "你想測量的文字"
  python3 measure.py --compare "文本1" "文本2" "文本3"
  python3 measure.py --file article.txt
"""

import sys
import argparse
import numpy as np

MODEL = "mlx-community/Qwen2.5-14B-Instruct-4bit"
_model = None
_tokenizer = None


def load_model():
    global _model, _tokenizer
    if _model is None:
        try:
            import mlx.core as mx
            from mlx_lm import load
        except ImportError:
            print("請先安裝：pip install mlx-lm numpy")
            sys.exit(1)
        print(f"載入模型：{MODEL}（首次需下載 ~8GB）", file=sys.stderr)
        _model, _tokenizer = load(MODEL)
    return _model, _tokenizer


def compute_ppl(text: str) -> dict:
    """計算文本的 PPL 和每個 token 的驚奇度"""
    import mlx.core as mx

    model, tokenizer = load_model()
    tokens = tokenizer.encode(text)

    if len(tokens) < 2:
        return {"ppl": 0, "avg_surprisal": 0, "surprisals": [], "tokens": [], "error": "文本太短"}

    input_ids = mx.array(tokens)[None]
    logits = model(input_ids)[0]
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    surprisals = []
    decoded_tokens = []
    for i, tid in enumerate(tokens[1:]):
        lp = float(log_probs[i, tid])
        surprisals.append(-lp / np.log(2))
        decoded_tokens.append(tokenizer.decode([tid]))

    avg_s = float(np.mean(surprisals))
    return {
        "ppl": float(2 ** avg_s),
        "avg_surprisal": avg_s,
        "max_surprisal": float(np.max(surprisals)),
        "std_surprisal": float(np.std(surprisals)),
        "surprisals": surprisals,
        "tokens": decoded_tokens,
    }


def print_result(text: str, r: dict, verbose: bool = True):
    ppl = r["ppl"]
    bar_len = min(int(np.log2(ppl + 1) * 3), 30)
    bar = "█" * bar_len

    # 邊界等級
    if ppl >= 80:
        level = "🔥 極高邊界"
    elif ppl >= 50:
        level = "⚡ 高邊界"
    elif ppl >= 25:
        level = "  中等邊界"
    else:
        level = "  低（舒適區）"

    print(f"\nPPL = {ppl:.1f}  {bar}  {level}")
    print(f"文字：{text[:80]}{'...' if len(text) > 80 else ''}")

    if verbose and r["tokens"]:
        # 顯示最驚奇的 5 個 token
        pairs = sorted(zip(r["tokens"], r["surprisals"]),
                       key=lambda x: x[1], reverse=True)[:5]
        print("最讓模型意外的 tokens：")
        for tok, s in pairs:
            flag = "🔥" if s > 15 else ("⚡" if s > 8 else "  ")
            tok_bar = "█" * min(int(s / 2), 12)
            print(f"  {flag} '{tok}': {s:.1f} bits  {tok_bar}")


def analyze_file(filepath: str):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # 按段落切分
    paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
    print(f"分析文件：{filepath}（{len(paragraphs)} 段）\n")

    results = []
    for i, para in enumerate(paragraphs):
        if len(para) < 10:
            continue
        r = compute_ppl(para)
        r["text"] = para
        r["para_n"] = i + 1
        results.append(r)
        print_result(para, r, verbose=False)

    if results:
        print(f"\n{'='*60}")
        print("段落排名（PPL 由高到低）：\n")
        results.sort(key=lambda x: x["ppl"], reverse=True)
        for rank, r in enumerate(results[:10], 1):
            bar = "█" * min(int(np.log2(r["ppl"] + 1) * 2), 20)
            print(f"  {rank:2d}. [段{r['para_n']}] PPL={r['ppl']:.1f}  {bar}")
            print(f"      \"{r['text'][:60]}...\"")

        avg_ppl = np.mean([r["ppl"] for r in results])
        print(f"\n全文平均 PPL：{avg_ppl:.1f}")


def main():
    parser = argparse.ArgumentParser(description="認知邊界驚奇度測量工具")
    parser.add_argument("texts", nargs="*", help="要分析的文字")
    parser.add_argument("--compare", action="store_true", help="比較多段文字")
    parser.add_argument("--file", "-f", help="分析整篇文章文件")
    parser.add_argument("--model", default=MODEL, help="MLX 模型名稱")
    args = parser.parse_args()

    global MODEL
    MODEL = args.model

    if args.file:
        analyze_file(args.file)
        return

    if not args.texts:
        # 互動模式
        print("認知邊界測量工具（輸入 q 退出）")
        load_model()
        while True:
            text = input("\n輸入文字：").strip()
            if text.lower() in ("q", "quit", "exit"):
                break
            if text:
                r = compute_ppl(text)
                print_result(text, r)
        return

    # 分析輸入的文字
    if args.compare or len(args.texts) > 1:
        # 比較模式
        print(f"比較 {len(args.texts)} 段文字...\n")
        results = []
        for text in args.texts:
            r = compute_ppl(text)
            r["text"] = text
            results.append(r)
            print_result(text, r)

        print(f"\n{'='*60}")
        print("排名（PPL 由高到低）：\n")
        results.sort(key=lambda x: x["ppl"], reverse=True)
        for i, r in enumerate(results, 1):
            bar = "█" * min(int(np.log2(r["ppl"] + 1) * 3), 30)
            print(f"  {i}. PPL={r['ppl']:.1f}  {bar}")
            print(f"     \"{r['text'][:60]}...\"")
    else:
        # 單段分析
        r = compute_ppl(args.texts[0])
        print_result(args.texts[0], r)


if __name__ == "__main__":
    main()
