# Limitation 3 trên PhoBERT-base và ViBidLQA

Tất cả điểm EM/F1 trong bảng đo sau fine-tune với cùng split và seed 2024. Sampling v5 chạy hai tiến trình trên hai Tesla T4. Dense v8 dùng một GPU. [Sampling v5](https://www.kaggle.com/code/lctrnnguynkhi/p-pruning-phobert-base-vibidlqa-sampling/output?scriptVersionId=378557738) · [Dense v8](https://www.kaggle.com/code/lctrnnguynkhi/p-pruning-phobert-base-vibidlqa-dense/output?scriptVersionId=378574524)

| Cấu hình | Token calibration | FLOPs giữ lại | Dev EM / F1 | Test EM / F1 | Báo cáo |
|---|---:|---:|---:|---:|---|
| Dense | — | 100% | 44,32 / 77,25 | 31,10 / 66,28 | [JSON](results/dense_v8/results.json) |
| Ngẫu nhiên | 200 | 59,73% | 18,74 / 51,94 | 2,60 / 28,17 | [JSON](results/v5/random/results.json) |
| Phân tầng nhẹ | 200 | 59,44% | 31,17 / 63,31 | 15,90 / 47,71 | [JSON](results/v5/light/results.json) |
| Ngẫu nhiên | 400 | 59,70% | 15,86 / 47,81 | 1,80 / 24,21 | [JSON](results/v5/random/results.json) |
| Phân tầng nhẹ | 400 | 59,69% | 20,18 / 51,67 | 6,10 / 31,21 | [JSON](results/v5/light/results.json) |

## Test EM / F1 theo số cửa sổ

| Cấu hình | Token calibration | 1 cửa sổ (420 câu) | 2 cửa sổ (134 câu) | ≥3 cửa sổ (446 câu) |
|---|---:|---:|---:|---:|
| Dense | — | 29,52 / 65,81 | 24,63 / 64,76 | 34,53 / 67,19 |
| Ngẫu nhiên | 200 | 3,10 / 29,78 | 0,75 / 25,31 | 2,69 / 27,51 |
| Phân tầng nhẹ | 200 | 15,71 / 45,86 | 12,69 / 45,18 | 17,04 / 50,21 |
| Ngẫu nhiên | 400 | 1,90 / 27,74 | 2,24 / 24,73 | 1,57 / 20,74 |
| Phân tầng nhẹ | 400 | 7,38 / 34,17 | 5,97 / 32,59 | 4,93 / 28,02 |

Thư mục từng lượt có manifest, và mỗi nhánh của v5 có file runtime ghi VRAM và RAM tiến trình đỉnh. Cấu hình chia đều có kiểm tra hạn ngạch trên CPU, chưa có kết quả fine-tune để báo cáo. [Hướng dẫn và hạn ngạch](README.md)
