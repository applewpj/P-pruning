# Chạy các thực nghiệm P-pruning

| Thực nghiệm | Script hoặc hướng dẫn | Kết quả |
|---|---|---|
| Figure 2 trên GLUE | [MRPC](figure2/mrpc/README.md), [SST-2](figure2/sst2/README.md), [QNLI](figure2/qnli/README.md) | [MRPC](figure2/mrpc/RESULTS.md), [SST-2](figure2/sst2/RESULTS.md), [QNLI](figure2/qnli/RESULTS.md) |
| Table 2 | [Notebook chọn tác vụ và điều kiện ablation](table2_selected_tasks/README.md) | [Báo cáo theo lượt](table2_selected_tasks/results/) |
| Figure 3 trên GPT-2 | [WikiText-2](figure3/wikitext2/README.md), [PTB](figure3/ptb/README.md), [UVW-2026](figure3/uvw/README.md) | [WikiText-2](figure3/wikitext2/RESULTS.md), [PTB](figure3/ptb/RESULTS.md), [UVW-2026](figure3/uvw/RESULTS.md) |
| Figure 4 trên MNLI | [Runner Python](figure4/run_figure4.py), [notebook](figure4/figure4_mnli.ipynb) | [Báo cáo theo phiên](figure4/RESULTS.md) |
| Figure 5 trên MRPC và STS-B | [Runner Python](figure5/run_figure5.py), [notebook](figure5/figure5_mrpc_stsb.ipynb) | [Báo cáo theo phiên](figure5/RESULTS.md) |
| PhoBERT-base-v2 trên VlogQA | — | [Bảng EM/F1](vlogqa/RESULTS.md) |
| Limitations 2 và 3 trên GPT-2/UVW, cùng ablation λ | [Hướng dẫn chạy](figure3/uvw/README.md) | [Kết quả mở rộng](figure3/uvw/RESULTS.md#thực-nghiệm-mở-rộng) |
| Limitation 1 trên PhoBERT-base/large và ViBidLQA | [Runner và hướng dẫn](limitations/phobert_vibidlqa_profile/README.md) | [Số liệu từng lượt](limitations/phobert_vibidlqa_profile/results/) |
| Limitation 2 trên PhoBERT-large/ViBidLQA | [Runner và hướng dẫn](limitations/phobert_vibidlqa/README.md) | [EM/F1 và kết quả phân cụm](limitations/phobert_vibidlqa/RESULTS.md) |
| Limitation 3 trên PhoBERT-base/ViBidLQA và dense | [Các chiến lược lấy mẫu và launcher 2 GPU](limitations/phobert_vibidlqa_sampling/README.md) | [EM/F1, manifest và runtime](limitations/phobert_vibidlqa_sampling/RESULTS.md) |

## Imported experiments

The experiment folders are organized by figure. The original aggregate scores
are in result.md. ViBidLQA Figure 4 is prepared code, with no measured results
in that file. The shared/P-pruning-main snapshot preserves the modified
implementations used by the imported experiment wrappers.

For VlogQA, set VLOGQA_DATA_DIR to the directory containing train.json,
dev.json and test.json. For post-pruning and context evaluation, set
VLOGQA_CHECKPOINT_DIR to the PhoBERT baseline checkpoint directory. The
context evaluation packager expects phobert-pruned-checkpoints next to it.
