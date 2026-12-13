# I. Kết quả thực nghiệm Figure 2

## 1. MRPC

### 1.1 BERT-base

| Model | Dataset | Seed | Dev Accuracy (%) | Dev F1 (%) | Test Accuracy (%) | Test F1 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BERT-base | MRPC | 2024 | 87.50 | 91.10 | 84.52 | 88.80 |

### 1.2 Mask-Tuning và KCM — BERT-base, MRPC test, seed 2024

| Phương pháp | FLOPs | Dev Accuracy (%) | Test Accuracy (%) | Test F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| Mask-Tuning | 0.9 | 86.52 | 84.46 | 88.76 |
| Mask-Tuning | 0.8 | 85.29 | 84.00 | 88.47 |
| Mask-Tuning | 0.7 | 85.29 | 83.30 | 88.19 |
| Mask-Tuning | 0.6 | 82.60 | 81.10 | 87.03 |
| Mask-Tuning | 0.5 | 79.41 | 79.48 | 86.11 |
| Mask-Tuning | 0.4 | 82.11 | 78.55 | 84.45 |
| Mask-Tuning | 0.3 | 70.83 | 69.91 | 81.35 |
| Mask-Tuning | 0.2 | 31.62 | 33.51 | 0.00 |
| KCM | 0.9 | 85.05 | 83.59 | 88.00 |
| KCM | 0.8 | 86.03 | 82.55 | 87.26 |
| KCM | 0.7 | 86.27 | 81.28 | 86.08 |
| KCM | 0.6 | 77.45 | 71.25 | 74.87 |
| KCM | 0.5 | 66.42 | 64.70 | 65.77 |
| KCM | 0.4 | 49.75 | 49.97 | 41.96 |
| KCM | 0.3 | 31.62 | 33.51 | 0.00 |
| KCM | 0.2 | 31.62 | 33.51 | 0.00 |


### 1.3 Dual-CP — BERT-base, MRPC, seed 2024

| FLOPs | Dev Accuracy (%) | Test Accuracy (%) | Test F1 (%) |
| ---: | ---: | ---: | ---: |
| 0.9 | 85.54 | 81.57 | 86.80 |
| 0.8 | 87.25 | 83.30 | 87.82 |
| 0.7 | 84.31 | 79.36 | 84.72 |
| 0.6 | 85.78 | 79.94 | 85.71 |
| 0.5 | 83.58 | 78.38 | 83.55 |
| 0.4 | 82.11 | 78.61 | 84.96 |
| 0.3 | 79.41 | 77.22 | 83.07 |
| 0.2 | 72.30 | 71.01 | 80.31 |

Dev là tập validation. Mức 20% dùng phân bổ ngân sách đã điều chỉnh (`proportional_retention_fallback`).

---

## 2. SST-2
### 2.1 BERT-base 

| Model | Dataset | Seed | Dev Accuracy (%) | Dev F1 (%) |
| --- | --- | ---: | ---: | ---: |
| BERT-base | SST-2 | 2024 | 92.78 | 92.93 |

### 2.2 MCK, Mask tuning

| Phương pháp | FLOPs | Dev Accuracy (%) | Dev F1 (%) |
| --- | ---: | ---: | ---: |
| Mask-Tuning | 0.9 | 92.78 | 92.93 |
| Mask-Tuning | 0.8 | 92.78 | 92.93 |
| Mask-Tuning | 0.7 | 93.12 | 93.24 |
| Mask-Tuning | 0.6 | 91.86 | 91.90 |
| Mask-Tuning | 0.5 | 91.28 | 91.30 |
| Mask-Tuning | 0.4 | 89.68 | 89.49 |
| Mask-Tuning | 0.3 | 62.04 | 40.57 |
| Mask-Tuning | 0.2 | 49.08 | 0.00 |
| KCM | 0.9 | 92.32 | 92.46 |
| KCM | 0.8 | 92.09 | 92.24 |
| KCM | 0.7 | 87.61 | 86.70 |
| KCM | 0.6 | 83.49 | 81.73 |
| KCM | 0.5 | 81.88 | 80.30 |
| KCM | 0.4 | 79.93 | 80.62 |
| KCM | 0.3 | 54.01 | 17.66 |
| KCM | 0.2 | 49.08 | 0.00 |

### 2.3 Dual-CP

| Phương pháp | FLOPs | Dev Accuracy (%) | Dev F1 (%) |
| --- | ---: | ---: | ---: |
| Dual-CP | 0.9 | 92.66 | 92.95 |
| Dual-CP | 0.8 | 92.32 | 92.40 |
| Dual-CP | 0.7 | 92.20 | 92.53 |
| Dual-CP | 0.6 | 92.32 | 92.56 |
| Dual-CP | 0.5 | 91.28 | 91.52 |
| Dual-CP | 0.4 | 89.33 | 89.72 |
| Dual-CP | 0.3 | 87.27 | 87.73 |
| Dual-CP | 0.2 | 87.27 | 87.40 |

## 3. QNLI
### 3.1 BERT-base

| Model | Dataset | Seed | Dev Accuracy (%) | Dev F1 (%) |
| --- | --- | ---: | ---: | ---: |
| BERT-base | QNLI | 2024 | 91.43 | 91.32 |

### 3.2 MCK, Mask tuning

| Phương pháp | FLOPs | Dev Accuracy (%) | Dev F1 (%) |
| --- | ---: | ---: | ---: |
| Mask-Tuning | 0.9 | 91.43 | 91.29 |
| Mask-Tuning | 0.8 | 91.43 | 91.36 |
| Mask-Tuning | 0.7 | 90.98 | 90.98 |
| Mask-Tuning | 0.6 | 90.30 | 90.27 |
| Mask-Tuning | 0.5 | 88.45 | 88.22 |
| Mask-Tuning | 0.4 | 83.84 | 82.58 |
| Mask-Tuning | 0.3 | 75.95 | 78.68 |
| Mask-Tuning | 0.2 | 64.52 | 72.23 |
| KCM | 0.9 | 90.15 | 89.81 |
| KCM | 0.8 | 87.81 | 86.95 |
| KCM | 0.7 | 86.93 | 85.98 |
| KCM | 0.6 | 85.32 | 85.04 |
| KCM | 0.5 | 82.56 | 82.69 |
| KCM | 0.4 | 70.75 | 62.58 |
| KCM + head pruning | 0.3 | 50.58 | 67.16 |
| KCM + head pruning | 0.2 | 50.54 | 67.14 |


### 3.3 Dual-CP

| Phương pháp | FLOPs | Dev Accuracy (%) | Dev F1 (%) |
| --- | ---: | ---: | ---: |
| Dual-CP | 0.9 | 91.31 | 91.41 |
| Dual-CP | 0.8 | 90.96 | 91.03 |
| Dual-CP | 0.7 | 89.99 | 89.90 |
| Dual-CP | 0.6 | 89.57 | 89.59 |
| Dual-CP | 0.5 | 88.67 | 88.72 |
| Dual-CP | 0.4 | 87.10 | 87.34 |
| Dual-CP | 0.3 | 85.28 | 85.20 |
| Dual-CP | 0.2 | 83.87 | 83.29 |

# II. Kết quả thực nghiệm Figure 3

## 1. Wikitext-2

### 1.1 Baseline

| Model | Dev Perplexity | Test Perplexity |
| --- | ---: | ---: |
| GPT-2 | 15.56 | 14.87 |

### 1.2 KCM, Mask-Tuning

| Phương pháp | FLOPs | Dev Perplexity | Test Perplexity |
| --- | ---: | ---: | ---: |
| KCM | 0.9 | 19.27 | 18.20 |
| KCM | 0.8 | 34.23 | 31.86 |
| KCM | 0.7 | 128.81 | 116.33 |
| KCM | 0.6 | 790.36 | 697.93 |
| KCM | 0.5 | 1056.94 | 1019.21 |
| Mask-Tuning | 0.9 | 17.40 | 16.56 |
| Mask-Tuning | 0.8 | 22.98 | 21.68 |
| Mask-Tuning | 0.7 | 61.01 | 56.80 |
| Mask-Tuning | 0.6 | 129.47 | 115.65 |
| Mask-Tuning | 0.5 | 492.65 | 466.29 |

### 1.3 Dual-CP

| FLOPs | Dev Perplexity | Test Perplexity |
| ---: | ---: | ---: |
| 0.9 | 16.48 | 15.72 |
| 0.8 | 17.89 | 16.92 |
| 0.7 | 20.06 | 18.75 |
| 0.6 | 23.25 | 21.54 |
| 0.5 | 27.43 | 25.36 |

## 2. PTB

### 1.1 Baseline

| Model | Dev Perplexity | Test Perplexity |
| --- | ---: | ---: |
| GPT-2 | 20.12 | 18.52 |

### 1.2 KCM, Mask-Tuning

| Phương pháp | FLOPs | Dev Perplexity | Test Perplexity |
| --- | ---: | ---: | ---: |
| KCM | 0.9 | 25.64 | 23.41 |
| KCM | 0.8 | 92.82 | 81.43 |
| KCM | 0.7 | 701.83 | 556.66 |
| KCM | 0.6 | 1301.39 | 1086.13 |
| KCM | 0.5 | 1473.52 | 1414.13 |
| Mask-Tuning | 0.9 | 22.54 | 20.66 |
| Mask-Tuning | 0.8 | 30.56 | 27.66 |
| Mask-Tuning | 0.7 | 50.40 | 43.14 |
| Mask-Tuning | 0.6 | 149.22 | 124.49 |
| Mask-Tuning | 0.5 | 596.18 | 509.82 |

### 1.3 Dual-CP

| FLOPs | Dev Perplexity | Test Perplexity |
| ---: | ---: | ---: |
| 0.9 | 21.26 | 19.57 |
| 0.8 | 22.98 | 21.02 |
| 0.7 | 25.25 | 23.12 |
| 0.6 | 28.57 | 26.05 |
| 0.5 | 33.88 | 30.73 |

# Kết quả thực nghiệm dataset VlogQA

## 1. PhoBERT-base-v2

| Flops | EM Dev | F1 Dev | EM Test | F1 Test |
|---|---:|---:|---:|---:|
| 1 | 45.15 | 68.80 | 48.49 | 70.25 |
| 0.9 | 46.05 | 67.46 | 48.02 | 69.04 |
| 0.8 | 43.34 | 66.07 | 46.70 | 67.80 |
| 0.7 | 38.94 | 60.31 | 40.40 | 60.65 |
| 0.6 | 40.04 | 61.24 | 43.03 | 63.37 |
| 0.5 | 39.14 | 60.99 | 42.00 | 61.52 |
| 0.4 | 37.44 | 59.37 | 40.02 | 60.37 |
| 0.3 | 32.13 | 53.88 | 35.59 | 54.89 |
| 0.2 | 27.83 | 48.83 | 30.98 | 49.22 |
## 2. KCM — PhoBERT-base-v2 trên VlogQA

| FLOPs mục tiêu | EM Dev | F1 Dev | EM Test | F1 Test |
|---|---:|---:|---:|---:|
| 0.9 | 36.34 | 59.20 | 38.70 | 59.32 |
| 0.8 | 23.82 | 44.20 | 25.33 | 45.13 |
| 0.7 | 13.51 | 31.60 | 12.81 | 30.24 |
| 0.6 | 3.50 | 12.69 | 4.24 | 13.25 |
| 0.5 | 0.50 | 5.97 | 1.04 | 7.49 |
| 0.4 | 5.81 | 21.23 | 5.46 | 17.11 |
| 0.3 | 0.10 | 1.40 | 0.00 | 1.53 |
| 0.2 | 0.10 | 1.25 | 0.09 | 1.55 |

Hai mức 0.3 và 0.2 dùng kcm_head_extension, bổ sung cắt ngẫu nhiên attention head với seed 2024. FLOPs thực tế lần lượt là 0.299993 và 0.199990.

## 3. Mask Tuning — PhoBERT-base-v2 trên VlogQA

| FLOPs mục tiêu | EM Dev | F1 Dev | EM Test | F1 Test |
|---|---:|---:|---:|---:|
| 0.9 | 45.05 | 68.88 | 48.21 | 70.07 |
| 0.8 | 43.74 | 67.70 | 47.74 | 69.91 |
| 0.7 | 42.94 | 67.25 | 46.33 | 68.86 |
| 0.6 | 44.84 | 68.64 | 47.36 | 68.88 |
| 0.5 | 41.54 | 64.94 | 42.75 | 65.42 |
| 0.4 | 37.14 | 60.03 | 37.76 | 60.37 |
| 0.3 | 25.93 | 49.06 | 29.10 | 49.66 |
| 0.2 | 7.51 | 19.73 | 7.16 | 18.44 |


## 4. Kết quả thực nghiệm dataset ViBidLQA-EQA — Table 2

PhoBERT-base-v2, seed 2024, learning rate 2e-5, batch train/eval 16/8, 4 epoch, max length 256 token, overlap 64 token. Train/dev/test: 4.798/500/982 mẫu; 18 mẫu test không khớp span đã được loại.

| Cấu hình | FLOPs mục tiêu | EM Dev | F1 Dev | EM Test | F1 Test |
|---|---:|---:|---:|---:|---:|
| Baseline | 1.0 | 52.60 | 81.06 | 32.18 | 68.36 |
| Random | 0.6 | 44.00 | 75.19 | 25.87 | 60.68 |
| +MC | 0.6 | 46.40 | 75.95 | 26.99 | 61.45 |
| +CS | 0.6 | 45.20 | 77.66 | 26.07 | 62.91 |

## UIT-VSFC Sentiment — Table 2 (PhoBERT-base-v2)

| Cấu hình | FLOPs mục tiêu | Accuracy Dev (%) | Macro-F1 Dev (%) | Accuracy Test (%) | Macro-F1 Test (%) |
|---|---:|---:|---:|---:|---:|
| Baseline | 1.0 | 95.45 | 87.30 | 94.09 | 83.96 |
| Random | 0.6 | 94.69 | 84.04 | 93.52 | 81.26 |
| +MC | 0.6 | 93.49 | 80.75 | 91.69 | 76.61 |
| +CS | 0.6 | 94.19 | 84.40 | 93.30 | 81.51 |

## UIT-VSFC Sentiment - Figure 4 (PhoBERT-base-v2, T4)

### Hình phải: Thời gian fine-tune

| Phương pháp | FLOPs mục tiêu | Fine-tune (giây) | Speedup | Accuracy Dev (%) | Macro-F1 Dev (%) | Accuracy Test (%) | Macro-F1 Test (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 1.0 | 389.87 | 1.000x | 95.45 | 87.30 | 94.09 | 83.96 |
| Ours | 0.9 | 411.74 | 0.947x | 95.07 | 85.72 | 94.41 | 84.19 |
| Ours | 0.8 | 403.27 | 0.967x | 94.63 | 85.06 | 93.52 | 81.25 |
| Ours | 0.7 | 353.92 | 1.102x | 94.88 | 84.62 | 93.11 | 79.39 |
| Ours | 0.6 | 328.95 | 1.185x | 94.19 | 84.40 | 93.30 | 81.51 |
| Ours | 0.5 | 291.25 | 1.339x | 94.25 | 84.75 | 93.21 | 79.86 |
| Ours | 0.4 | 268.05 | 1.454x | 93.87 | 82.44 | 93.18 | 79.97 |
| Ours | 0.3 | 232.65 | 1.676x | 94.44 | 84.16 | 92.67 | 79.32 |
| Ours | 0.2 | 195.32 | 1.996x | 94.00 | 82.17 | 91.98 | 77.39 |

### Hình trái: Thời gian pruning

| Phương pháp | FLOPs mục tiêu | Pruning (giây) | Accuracy Dev (%) | Macro-F1 Dev (%) | Accuracy Test (%) | Macro-F1 Test (%) |
|---|---:|---:|---:|---:|---:|---:|
| Ours | 0.6 | 129.93 | 94.19 | 84.40 | 93.30 | 81.51 |
| Mask Tuning | 0.6 | 22.49 | 94.31 | 81.46 | 93.46 | 79.12 |
| KCM | 0.6 | 12.03 | 90.97 | 70.53 | 89.86 | 69.48 |
| Ours | 0.2 | 131.72 | 94.00 | 82.17 | 91.98 | 77.39 |
| Mask Tuning | 0.2 | 7.28 | 50.85 | 22.47 | 50.22 | 22.29 |
| KCM head extension | 0.2 | 11.30 | 51.17 | 22.99 | 50.57 | 22.90 |

Ours 0.6 lấy từ dòng `DONE FIGURE4 LEFT` và Ours 0.2 lấy từ dòng `DONE FIGURE4 RIGHT`. Hai dòng đều có đủ thời gian pruning, fine-tune và điểm dev/test. KCM tại 0.2 là bản mở rộng có cắt attention head ngẫu nhiên.
