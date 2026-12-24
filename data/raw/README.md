# data/raw/

存放原始采集 CSV 与同名元数据 JSON（只保存未滤波的原始数值）。
原始采集数据默认被 `.gitignore` 忽略，请勿直接手改原始文件；清洗或切片产物请写到 `data/processed/`（自行创建并同样忽略）。

`TODO(IMPL/D): 制定原始数据目录命名规范并与采集元数据字段对齐 | 输入: B 的数据集读取约定 | 输出: dataset_validator.py 与 recorder.py | 验收: validator 能扫描目录并输出完整质检报告`
