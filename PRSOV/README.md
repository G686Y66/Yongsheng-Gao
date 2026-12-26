# PRSOV shared detector | 160 epochs

Run in the extracted PRSOV directory. Training uses Linux, Python 3.10+, NumPy,
SciPy and g++ with C++17. The first run compiles core/native_kernel.cpp locally.
The directory must be writable. Tested with NumPy 2.3.5 and SciPy 1.17.0.

```bash
python -m pip install -r requirements.txt
python main_experiment.py
python reproduce_results.py --trained
```

The fixed configuration in config.json includes initialization, sampling,
address offsets, training and calibration parameters. Training uses only
data/development.npz (6,400 records), runs 68 + 84 + 8 supervised STDP epochs,
then calibrates the output currents. It writes output/trained.npz.
No previous runs, reference weights or test records are needed for training.
This release covers the final detector only. It omits historical searches,
comparison models and sensitivity experiments.

## Quick check and inference

Only NumPy is needed for these commands.

```bash
python reproduce_results.py
python predict.py model/PRSOV_160_equivalent.npz data/sealed_outer_test.npz predictions.npz
```

Input is a finite N × 66 matrix of successive pressure differences (samples
13–78 minus their respective preceding samples), as NPY or the differences
field in NPZ. Output contains predictions (0 normal, 1 fault) and decisions
(zero-based crossing step, 66 if no crossing).

Both checks compare IDs, labels, predictions and decisions against results/
and recompute Accuracy, eta and S. The trained check also compares model
arrays against the supplied detector. For each fault class, pair its 200
records with the same 200 normal records. Eta averages 1 − step/66 over
correct classifications. S averages that quantity with errors set to zero.
The seven equally weighted groups yield 95.0714%, 65.8815%, 62.7294%.
Counting each of the 1,600 records once yields 94.7500%, 64.0601%, 60.6970%.
This historical holdout was examined during earlier experiments.

## 中文说明

解压后在 PRSOV 目录执行第一组命令即可重训并核验。仅复算原模型时执行
`python reproduce_results.py` 即可。训练读取开发集与固定配置，生成的模型单独
写入 output，不覆盖原模型。七组等权统计会重复使用同一批正常记录，逐条统计
则每条记录只计一次。公开分发前请确认数据和代码的授权范围。
