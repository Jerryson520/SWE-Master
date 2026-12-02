# MiMo teacher rollout → Qwen3.5 OpenRLHF SFT 数据

入口将已评分的 teacher 轨迹预处理为可供 OpenRLHF 直接加载的数据。评分产物来自 [R2E-Gym](../../R2E-Gym/scripts/README_mimo_teacher.md) 或 [SWE-smith](../../R2E-Gym/scripts/README_mimo_swesmith.md) 的采集流程。

## 运行

以下命令从仓库根目录运行。预处理和数据回读使用支持 Qwen3.5 的 Transformers 与 Jinja2，已用 Transformers 5.15.0 和 Tokenizers 0.22.2 验证。`QWEN35_TOKENIZER` 指向本地的 Qwen3.5-4B tokenizer 目录，包含 `tokenizer.json`、`tokenizer_config.json`、`config.json` 和 `chat_template.jinja`。

```bash
SFT_SCRIPT=OpenRLHF_SFT/SFT_data_pre_process
export QWEN35_TOKENIZER="$HOME/models/Qwen3.5-4B-tokenizer"
PY=python3
```

| 数据集 | 最终索引 | 单条评分 | 候选 |
|---|---|---|---|
| R2E（默认） | `verification-index.jsonl` | `verification/<unit_id>/score.json` | `completed` 且 `reward=1` |
| SWE-smith | `scoring/score-index.jsonl` | `scoring/<unit_id>/score.json` | `graded` 且 `reward=1` |

**R2E 历史 300×3 批次**默认校验 722 个通过单元。其他 R2E 批次用 `--expected-successes` 指定最终评分汇总中的通过数。将 `R2E_RUN` 指向有完整评分产物的目录。

```bash
OUT="$HOME/sft/r2e-300x3"
"$PY" -u "$SFT_SCRIPT/prepare_mimo_sft.py" \
  --run "$R2E_RUN" \
  --output-dir "$OUT" --workers 4
```

**SWE-smith 2000×3 批次**在评分程序写出最终索引和 `scoring/score-summary.json` 后运行。入口按单元对账，通过数取自该批汇总。将 `SWESMITH_RUN` 指向这批 rollout 目录，`SWESMITH_VERIFIERS` 指向采集时使用的评分清单。

```bash
OUT="$HOME/sft/swesmith-2000x3"
"$PY" -u "$SFT_SCRIPT/prepare_mimo_sft.py" \
  --dataset swesmith --run "$SWESMITH_RUN" \
  --verifiers "$SWESMITH_VERIFIERS" \
  --output-dir "$OUT" --workers 4
```

每次运行使用独立于原始 rollout 的新输出目录。保留对应的 `OUT`，读回并校验该批的全部训练和验证样本。

```bash
"$PY" "$SFT_SCRIPT/audit_mimo_sft.py" --data "$OUT" --workers 4
```

运行转换和真实 tokenizer 单元测试。`QWEN35_TOKENIZER` 使用上面的同一目录。

```bash
"$PY" -m unittest discover -s "$SFT_SCRIPT" -p test_mimo_sft.py -v
```

## 转换和筛选

- 使用上表中的通过条件。SWE-smith 以 `unit_id` 关联索引、单条评分与轨迹，再核对 attempt 和补丁。评分失败或出错的条目只计入评分对账。
- 校验原生 `.traj.json`、实际 HTTP 响应、工具定义、patch SHA256 和评分关联。
- 原始轨迹不变；原样保留消息内容及 reasoning，仅把工具参数 JSON 字符串解析成对象供 Qwen3.5 模板渲染。
- 不向模型输入加入 verifier 的预期结果、评分字段或 gold patch。请求记录只用来核对，不把多个 attempt 当作训练样本。
- 保留全部工具结果及安全反馈；`POLICY_BLOCKED` 对应的整个 assistant turn 零监督。
- 同一道 instance 的全部 rollout 固定进入同一个 split：SHA256("42:" + instance_id) 模 100，前 5% 为 validation。
- SWE-smith 中达到轮数上限（`LimitsExceeded`）且评分通过的轨迹保留原始消息。核对请求、工具响应、补丁和 attempt 后按同一模板计算完整长度。如果未超过上限且缺少完整结束，预处理报告审计错误。
- 超过 81,920 tokens 拒绝，不截断。通过但超长的源样本仍保存在 filtered/，具体名单见 rejected.json。

## 模板依据与已知边界

训练模板逐字采用 TRL 固定提交，SHA256 为 `f2ca89199b6b8999c47fa4468bb86e0e789cead93b835aab9a3793ff4efe4f9d`。 [TRL 训练模板](https://github.com/huggingface/trl/blob/4917fe6f8639c0987042fc8599930006790931bf/trl/chat_templates/qwen3_5_think_training.jinja) · [Apache-2.0 许可证](../chat_templates/LICENSE-TRL)

Serving 模板仅去除 generation/endgeneration 标记，训练与 serving 完整渲染的文本、token IDs 必须相同。保留 TRL 的多轮 reasoning 策略；多次真实 user turn 时与原始模型模板的历史 reasoning 行为不同，测试对此明确区分。本批所有任务都只有一个真实 user turn，全量另核对原始基座模板的完整渲染。

空 reasoning 时，推理 prompt 最后一个换行 token 198，在完整渲染中成为双换行 token 271。审计保留并单独计数这一处上游差异。其他前缀差异会让审计失败。

## Loss mask

- 通过 `return_assistant_tokens_mask=True` 获取 target-aligned generation mask。
- 用独立的字符区间、token offsets 和每轮实际 prompt/完成文本重建监督区间，与 HF mask 逐项比较。
- `loss_mask[t] = target_mask[t+1]`；最后一位为 0。
- assistant header、预填 think 前缀、system/user/tool 结果不作为监督目标；reasoning、`</think>`、回答及 tool call 为监督目标，受策略拦截的 assistant turn 除外。
- 空 reasoning 的首个监督目标是 `</think>`，合并后的双换行 token 不作为目标。
- 注意 predictor mask 的最后一个 prompt 位置可能为 1，因为它预测首个 assistant 目标，不能据此判断 prompt 被监督。

## 产物和训练端要求

- `filtered/train.jsonl`, `filtered/validation.jsonl`：该批通过评分的结构化源样本，包含后续可能因长度被拒绝的条目。
- `tokenized/train.jsonl`, `tokenized/validation.jsonl`：真正供 OpenRLHF 训练的预分词样本，含 input_ids、attention_mask、左移 loss_mask 和 assistant_target_ranges。
- schema：`mimo-pretokenized-qwen35-thinking-v1`。
- `final_summary.json`, `sample-audit.json`, `rejected.json`, `saved_data_audit.json`：统计与审计。
- `templates/`, `tokenizer/`, `template_manifest.json`：固定模板、tokenizer 与源文件指纹。原始基座 tokenizer 未修改；输出 tokenizer bundle 安装 serving 模板，供后续导出复用。
- `decoded_samples/`：渲染文本与逐 token TSV；TSV 同时列出 target_mask 和 predictor_loss_mask。
- `check_mimo_openrlhf.py`：在有 PyTorch 的环境检查实际 OpenRLHF 数据读取、padding、SFTLoss 数值及梯度；仅使用保存样本和合成 logits，不是模型训练。

训练机使用本仓库锁定的 OpenRLHF 子模块，按 `mimo-pretokenized-qwen35-thinking-v1` 加载 `tokenized/` 中现成的 token 和 loss mask。导出和 serving 复用该数据目录固定的 serving 模板。
