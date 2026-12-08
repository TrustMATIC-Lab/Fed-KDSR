# 配置文件说明

- `fed_kdsr.json`：主方法和两项消融的论文配置摘要。
- `public_sgd.json`：实际传递给主方法和消融原生训练程序的最终公共 SGD 参数。
- `federated_baselines.json`：四种联邦对比方法的主要参数摘要，完整机制和各场景设置以原生执行源码为准。
- `local_er.json`、`local_lwf.json`：两个传统方法的原始实验合同，包含训练、采样和评估设置。
- `scenarios.json`：四个场景、随机种子和评估分区。

除 public_sgd.json 外，上述 JSON 是配置记录，不会自动覆盖原生源码中的训练设置。请勿通过只修改摘要来改变训练参数。
