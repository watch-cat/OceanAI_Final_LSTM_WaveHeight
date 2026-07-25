# PyTorch MPS 下 LSTM 测试结果严重偏差分析

## 1. 问题概述

在同一台 M5 Mac、相同数据及超参数下，`train_lstm_point.py` 使用 CPU 训练时测试集表现正常，而使用 MPS 训练时出现明显异常：

- MPS 最佳测试结果：RMSE `0.9837`，R² `0.0360`
- CPU 最佳测试结果：RMSE `0.2095`，R² `0.9563`

本次分析基于：

- [`train_lstm_point.py`](../train_lstm_point.py)
- [`metrics_20260725_035058.json`](../data/outputs_lstm_point/metrics_20260725_035058.json)（MPS）
- [`metrics_20260725_035330.json`](../data/outputs_lstm_point/metrics_20260725_035330.json)（CPU）
- 本机 PyTorch `2.12.0` 的 MPS 实际复现结果

## 2. 结论

严重偏差的直接触发点是多层 `nn.LSTM` 启用了内置 dropout：

```python
self.lstm = nn.LSTM(
    input_size=input_size,
    hidden_size=hidden_size,
    num_layers=num_layers,  # 当前为 2
    batch_first=True,
    dropout=dropout,        # 当前为 0.1
)
```

代码的模型逻辑本身并无明显错误，但 `num_layers=2` 与 `dropout=0.1` 的组合触发了 PyTorch 2.12.0 MPS LSTM 后端的计算图缓存及 dropout 缺陷。

## 3. 根本原因

PyTorch 2.12.0 的 MPS LSTM 实现存在两个相互关联的问题：

1. LSTM 计算图缓存键没有包含 `train`/`eval` 状态。因此，相同输入形状的 eval 前向可能错误复用此前建立的训练图。
2. LSTM 内置 dropout 被编译进缓存图后，会在多次训练前向中重复使用同一张 dropout mask，而不是每次重新随机生成。

对应的 PyTorch 2.12.0 源码中：

- [LSTM 缓存键未包含 `train` 状态](https://github.com/pytorch/pytorch/blob/v2.12.0/aten/src/ATen/native/mps/operations/RnnOps.mm#L134-L137)
- [dropout 被直接加入缓存图](https://github.com/pytorch/pytorch/blob/v2.12.0/aten/src/ATen/native/mps/operations/RnnOps.mm#L213-L215)

当前 PyTorch 主线已经分别加入 `train` 缓存键，并改用带随机状态的 dropout mask；源码注释也明确说明旧实现会在每次 forward 中复用相同 mask：

- [缓存键加入 `train` 状态](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/mps/operations/RnnOps.mm#L138-L141)
- [固定 dropout mask 问题及新实现](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/mps/operations/RnnOps.mm#L220-L224)

## 4. 为何训练指标正常而测试指标异常

脚本使用了不同的训练、测试 batch size：

```python
train_loader = DataLoader(..., batch_size=64)
test_loader  = DataLoader(..., batch_size=256)
```

每个 epoch 结束后，脚本依次使用两个 loader 进行评估：

```python
ytr_n, ytrhat_n = predict_all(model, train_loader, device)
yte_n, ytehat_n = predict_all(model, test_loader, device)
```

由此形成以下过程：

1. MPS 使用 batch size 64 建立带固定 dropout mask 的训练图。
2. 训练集评估同样使用 batch size 64。即使代码已经调用 `model.eval()`，MPS 仍错误复用原训练图，因此记录到的是带固定 mask 的“伪 eval”结果，训练指标被明显高估。
3. 测试集使用 batch size 256，输入形状发生变化，MPS 会建立新的 eval 图。此时 dropout 真正关闭，模型对固定 mask 的依赖被暴露，测试预测退化。

因此，训练集与测试集 batch size 不同不是根本错误，但它使 MPS 后端缺陷在测试指标中明显暴露。简单统一 batch size 可能掩盖异常，却不能解决模型训练失效的问题。

## 5. 复现证据摘要

- 两层 LSTM、`dropout=0` 时，MPS 与 CPU 输出逐点一致。
- 两层 LSTM、`dropout=0.1` 时，MPS batch size 64 的结果与真正 eval/CPU 结果严重不一致。
- 对同一输入连续执行两次训练态 forward：
  - CPU 最大输出差异为 `0.0311`，说明 dropout mask 正常变化；
  - MPS 输出差异严格为 `0`，说明 dropout mask 被固定复用。
- MPS 第 25 epoch 在 JSON 中记录的训练指标为 RMSE `0.2694`、R² `0.8814`；但将保存的同一 checkpoint 放到 CPU 上正常评估后，训练指标变为 RMSE `0.7201`、R² `0.1528`。
- 该 checkpoint 在 CPU 上得到的测试指标为 RMSE `0.9836728`、R² `0.0360423`，与 MPS JSON 完全一致，说明低测试指标反映了保存模型在正常 eval 模式下的真实表现。

## 6. 排除项

以下位置不是本次 CPU/MPS 严重差异的根因：

- 数据标准化及反标准化；
- `metrics_np()` 中的 RMSE、MAE 和 R² 计算；
- `predict_all()` 中的 `model.eval()`；
- MPS 张量转 CPU 后调用 NumPy；
- `shuffle=False`。它可能影响一般训练效果，但不能解释本次设备间的系统性差异。

综上，本次异常应归因于 **PyTorch 2.12.0 MPS 后端中，多层 LSTM 内置 dropout 的固定掩码及 train/eval 计算图缓存缺陷**，本项目中的具体触发位置是 `nn.LSTM(..., num_layers=2, dropout=0.1)`。
