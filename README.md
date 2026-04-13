# CoTDN Project (lossless split)


## 目录结构

```text
CoTDN_project_lossless/
├─ train.py
├─ requirements.txt
├─ data/
│  ├─ __init__.py
│  └─ dataset.py
├─ models/
│  ├─ __init__.py
│  ├─ transition_phi.py
│  └─ CoTDN_model.py
├─ metrics/
│  ├─ __init__.py
│  ├─ ranking_metrics.py
│  ├─ template_metrics.py
│  └─ gate_metrics.py
└─ utils/
   ├─ __init__.py
   ├─ logger.py
   ├─ io_utils.py
   └─ time_features.py
```

## 运行

```bash
python train.py --data_dir ./processed_data_sit_tvt_all_NYC --save_path ./CoTDN_gatedB_phi_periodgate.pth --time_mode auto --gamma 0.5 --alpha 0.5 --use_gatedB_train --use_phi --phi_topk 200 --eta_phi 0.1 --n_periods 4
```

