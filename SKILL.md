---
name: cognitive-boundary-meter
description: 用本地 LLM（MLX + Qwen2.5-14B）計算文本的「認知邊界驚奇度」。PPL（困惑度）越高，代表文字越偏離模型訓練分布，越接近人類思維的認知邊界。使用時機：(1) 想知道自己寫的文章有多「邊界」，(2) 比較不同段落的原創性，(3) 找出哪些表達方式最出乎 AI 預料。觸發詞：「測量 PPL」「認知邊界」「驚奇度」「這段話有多邊界」。
---

# cognitive-boundary-meter

用 MLX 在 Apple Silicon 本地計算文本困惑度（Perplexity），量化文字偏離 AI 訓練分布的程度。

## 原理

語言模型預測每個 token 的機率。PPL（Perplexity）= 平均每個 token 讓模型「意外」的程度：
- **PPL 低**（< 20）= 模型輕鬆預測 = 文字在訓練分布的舒適區 = 相對「平庸」
- **PPL 高**（> 50）= 模型困惑 = 文字偏離訓練分布 = 更接近認知邊界

## 環境需求

- Apple Silicon Mac（M1/M2/M3/M4）
- 24GB unified memory 以上（跑 14B 模型）
- Python 3.9+

## 安裝

```bash
pip install mlx-lm numpy
# 首次執行會自動下載模型（約 8GB）
```

## 使用方式

```bash
# 分析單段文字
python3 scripts/measure.py "你想測量的文字"

# 分析多段並排名
python3 scripts/measure.py --compare \
  "平庸文本：努力就會成功" \
  "你的文章：語言模型是把大數據訓練後來預測下一個值"

# 分析整篇文章（從文件讀取）
python3 scripts/measure.py --file article.txt
```

## 結果解讀

```
PPL=120  → 極高邊界，模型完全沒料到這個表達
PPL=50   → 高邊界，跨域思維或罕見搭配
PPL=20   → 中等，部分原創
PPL=10   → 低，標準表達，模型輕鬆預測
```

## 關鍵發現（2026-03-29 測試）

用 Qwen2.5-14B 測試大楊三篇文章的結果：

| 文章 | 平均 PPL |
|------|---------|
| 旅行的意義 | **70.2**（最高）|
| SOP 的極限 | 41.8 |
| AI 時代的重新定義 | 41.0 |
| 平庸文本（對照組）| 13.5 |

PPL 最高的段落是「我想是少了 sorting 吧...」（PPL=120.6）——把英文技術詞彙插入中文日常語境，是讓模型最困惑的組合。

## 參考

- `scripts/measure.py`：主程式
- `references/methodology.md`：方法論說明
