# cognitive-boundary-meter 🧠

用本地 LLM 測量文本的「認知邊界驚奇度」——PPL 越高，表示這段文字越讓 AI 感到意外，越偏離訓練分布，越接近人類思維的邊界。

## 背景

語言模型是在預測「最可能的下一個 token」。如果一段話讓模型很困惑（高 PPL），代表這段話不走尋常路——它在訓練數據的邊界地帶。

**自我指涉的結果：**  
> 「語言模型是把大數據訓練後來預測下一個值，如果你過度相信它的輸出，你頂多是個很平庸的人。」  
> PPL = 58.8（比「努力就會成功」的 13.5 高 4 倍）

## 安裝

```bash
pip install mlx-lm numpy
python3 scripts/measure.py "你想測量的文字"
```

首次執行會下載 Qwen2.5-14B-4bit（約 8GB）。

## 用法

```bash
# 單段分析
python3 scripts/measure.py "努力就會成功，只要堅持下去，夢想終會實現。"

# 比較多段
python3 scripts/measure.py --compare \
  "平庸文字：努力就會成功" \
  "邊界文字：成功的本質是極低機率事件的邏輯外推"

# 分析整篇文章
python3 scripts/measure.py --file article.txt

# 互動模式
python3 scripts/measure.py
```

## 測試結果（Qwen2.5-14B）

| 文本 | PPL | 等級 |
|------|-----|------|
| 「旅行的意義」段1 | 120.6 | 🔥 極高 |
| 「SOP 的極限」段1 | 70.6 | 🔥 極高 |
| 「筆記是 experience replay」 | 56.2 | ⚡ 高 |
| 「努力就會成功」 | 13.5 | 低 |

## 需求

- Apple Silicon Mac（M1/M2/M3/M4）
- 24GB unified memory 以上
- Python 3.9+

## 方法論

見 `references/methodology.md`
