# ORB 恢复参数消融量化表（方案 B）

**数据集**：UZH-FPV indoor_45_2（640x480 @30fps, 500Hz IMU）
**评估**：离线确定性入口 `uzh_offline_test`，seed=42，tum_ape --no-scale，ATE RMSE
**基线**：A0（无 ORB 恢复，freq20+CLAHE off）= **3.48m / lk 1.35ms**
**掩码版基准**：B1（min_fail=8, nf=150, nlevels=8 硬编码, 掩码检测）= **1.995m / 11.34ms**

消融时除标注外均固定：nfeatures=150, scale_factor=1.2, fast_threshold=20, roi_margin=48, score_type=0(HARRIS), refine=0

---

## 1. 触发阈值 `lk_orb_min_fail`（掩码版，nlevels=8, nf=150）

| 取值 | 配置 | ATE (m) | lk_ms (ms) | 说明 |
|---|---|---|---|---|
| 8 | B1 (uzh_C) | 1.995 | 11.34 | 默认；触发最多，恢复最多 |
| 15 | B2 (uzh_D) | 1.802 | 10.30 | 触发帧少，精度略优 |
| 20 | B3 (uzh_E) | **2.950** | 9.43 | 触发太少，恢复不足，精度劣化 |

**结论**：8~15 区间安全；20 以上精度劣化。默认 8。

## 2. 金字塔层数 `lk_orb_nlevels`（ROI 版，其余=r3 参数）

| 取值 | 配置 | ATE (m) | lk_ms (ms) | 说明 |
|---|---|---|---|---|
| 8 | r8 | 1.712 | 9.70 | ROI 版基线 |
| 4 | r4 | **3.181** | 7.96 | **异常劣化，勿用** |
| **3** | **r3** | **1.441** | **6.90** | **最优，已采用** |
| 2 | r2 | 1.936 | 5.75 | |
| 1 | r1 | 1.790 | 4.04 | |

**结论**：nlevels 对匹配质量**非单调影响**（4 层是坏组合）。3 层为精度/成本甜点。成本随层数线性下降（r8 9.7 → r1 4.0ms）。

## 3. 打分类型 `lk_orb_score_type`（r3 基础上）

| 取值 | 配置 | ATE (m) | lk_ms (ms) | 说明 |
|---|---|---|---|---|
| 0=HARRIS | r3 | **1.441** | 6.90 | **采用** |
| 1=FAST | r3f | **2.466** | 6.90 | 劣化，勿用 |

**结论**：HARRIS 打分匹配质量显著优于 FAST，成本相同。

## 4. 恢复后精修 `lk_orb_refine`（r3 基础上）

| 取值 | 配置 | ATE (m) | lk_ms (ms) | 说明 |
|---|---|---|---|---|
| 0=直接采用 ORB 匹配点 | r3 | **1.441** | 6.90 | **采用** |
| 1=LK 精修 (win=11) | r3r | **2.056** | 7.06 | 劣化，勿用 |

**结论**：ORB 整像素匹配已可靠，小窗 LK 在运动模糊区反而收敛到错误位置。refine 保留参数但默认关闭。

## 5. 关键点数 `lk_orb_nfeatures`（掩码版历史实验）

| 取值 | 配置 | ATE (m) | lk_ms (ms) | 说明 |
|---|---|---|---|---|
| 150 | B1 (uzh_C) | 1.995 | 11.34 | 成本不变 |
| 100 | B1f (uzh_F) | 1.791 | 11.24 | 旧硬编码实验（当时代码 nf=100），成本不变 |

**结论**：nfeatures 不影响检测成本（ORB 掩码仍全图扫金字塔）；对精度影响小。

---

## 未消融参数（保留默认值，未单独实验）

| 参数 | 默认值 | 备注 |
|---|---|---|
| `lk_orb_scale_factor` | 1.2 | ORB 金字塔缩放因子 |
| `lk_orb_fast_threshold` | 20 | FAST 角点响应阈值 |
| `lk_orb_roi_margin` | 48.0 | ROI 裁剪外扩边距 px |
| `lk_orb_refine_win` | 11 | 精修 LK 窗口（仅 refine=1 生效，已弃用） |

## 6. ORB 成本开关（r3 基础上，seed=42）

离线入口：`uzh_offline_test`，数据：`indoor_45_2`，ATE 为 `tum_ape --no-scale` RMSE。
`lk_ms` 和 `orb_recover_cnt` 为 `tracker.csv` 全部 1965 帧的平均值。

| 取值 | 配置 | ATE (m) | avg lk_ms (ms) | avg orb_recover_cnt | 说明 |
|---|---|---:|---:|---:|---|
| downsample=0, interval=0 | r3（当前源码重跑） | **1.441** | **7.124** | 0.396 | 当前基线 |
| downsample=1, interval=0 | r3d1（坐标映射修正后重跑） | 2.756 | 3.609 | 0.642 | ROI 0.5x 检测，精度明显劣化 |
| downsample=0, interval=2 | r3i2（当前源码重跑） | 1.880 | 4.347 | 0.215 | 每 2 帧最多触发一次，精度劣化 |
| downsample=0, interval=3 | r3i3（当前源码重跑） | 2.564 | 3.412 | 0.137 | 每 3 帧最多触发一次，精度明显劣化 |

**结论**：两个成本开关都能降低平均 LK/ORB 路径成本，但在该高速序列上造成明显 ATE 劣化；当前生产配置保持 `lk_orb_downsample: 0`、`lk_orb_interval: 0`。本轮不采用组合配置。两个参数保留为最后备选项，后续只有在加入精度补偿或更强触发判据后才重新评估。所有复跑使用同一新编译二进制，并串行执行；脚本通过 lock 防止固定 ROS 节点名导致实验互相 shutdown。

---

## 最终选型（生产配置 `my_device/euroc_mono_imu_config.yaml`）

```yaml
lk_orb_fallback: 1
lk_orb_min_fail: 8
lk_orb_nfeatures: 150
lk_orb_nlevels: 3        # 消融最优
lk_orb_scale_factor: 1.2
lk_orb_fast_threshold: 20
lk_orb_roi_margin: 48.0
lk_orb_score_type: 0     # HARRIS
lk_orb_refine: 0         # 直接采用
lk_orb_refine_win: 11
lk_orb_downsample: 0  # ROI 降采样关闭；消融后保持精度优先
lk_orb_interval: 0    # 不降频；消融后保持恢复能力
```

**对比**：ATE 1.995 → **1.441m（-28%）**；lk_ms 11.0 → **6.9ms（-37%）**；ORB 增量成本 4.7 → **2.5ms/触发帧**。

## 版本对应

- `c91fb6d` 参数化（行为不变验证：vio.csv 逐字节一致）
- `56dca04` ROI 裁剪 + nlevels 消融
- `2776374` 生产配置采用（tag `B_orb_opt`）
