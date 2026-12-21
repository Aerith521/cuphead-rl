# scripts/

所有脚本都从仓库根目录运行（`python scripts/xxx.py`、`powershell -File scripts/xxx.ps1`），大部分脚本开头的注释写了用法和参数。

## 主要入口

| 脚本 | 作用 |
|---|---|
| `launch_games.ps1` | 开多个游戏实例（每个一个桥接端口，`-Headless` 无界面） |
| `train_ppo.py` | PPO 训练（古比 / 盐大厨 / 假环境） |
| `train_per_stage.ps1` | 盐大厨四个阶段各训一个网络（最终方案） |
| `eval_shield.py` | 评估：单阶段或整场，可开关护盾，可挂四个阶段网络 |
| `play_policy.py` / `record_video.py` | 开着画面看网络打，或按正常速度录视频 |
| `record_demos.py` / `train_bc.py` | 录自己的示范，做行为克隆 |

## 插件与环境检查（需要开着游戏）

`check_controls.py`、`check_lockstep.py`、`check_fast_reset.py`、`check_state_reader.py`、`check_live_start.py`、`probe_level.py`、`audit_scene.py`、`games_status.py`、`kick_fight.py`、`diag_speed.py`、`diag_transport.py`、`diag_dynamics.py`、`bench_random.py`

## 离线分析（读录下来的对局，不需要游戏）

- 训练进度：`salt_report.py`、`per_stage_report.py`、`full_run_report.py`、`night_report.py`、`s1_behaviour.py`、`salt_diagnose.py`
- 挨打来源：`attack_catalog.py`、`stage2_hit_analysis.py`、`stage4_entry_hp.py`、`generalization_analysis.py`
- 预测器 / 模拟器核对：`s2_predict_eval.py`、`s3_predict_check.py`、`s4_sim_check.py`、`player_sim_eval.py`、`player_sim_nb_check.py`、`s2_teacher_check.py`
- 护盾 / 规划器：`compare_shields_offline.py`、`judge_policies_offline.py`、`eval_planner_offline.py`
- 评估汇总：`eval_report.py`、`s2_compare.py`、`s2_ab_report.py`、`s4_test_table.py`、`data_stats.py`

## 世界模型、危险模型和模仿数据

`collect_data.py`、`train_world_model.py`、`eval_world_model.py`、`train_dreamer.py`、`train_danger.py`、`train_danger_map.py`、`train_motion.py`、`make_teacher_data.py`、`merge_bc.py`

## GPU 服务器

`sync_server.py`（ssh + tar 同步代码和数据）、`remote_train.sh`、`remote_chain.sh`。服务器的 ssh 别名从环境变量 `CUPHEAD_RL_SERVER` 读（默认 `gpu-server`）。

## 进程管理小工具

`run_bg.ps1`、`stop_run.ps1`、`count_run.ps1`、`run_eval_queue.py`、`hourly_snapshots.sh`、`keep_awake_until.ps1`、`mem_status.ps1`

## 实验记录（某一轮实验的一次性脚本）

这些脚本写死了当时的 run 名、时间和端口，留着是为了记录每一轮实验具体怎么跑的，不能直接复用：

- 第二阶段专项：`train_s2_spec.ps1`、`train_s2_spec_v2.ps1`、`train_s2_spec_v3.ps1`、`train_s2_ab.ps1`、`run_s2_ab.sh`
- 各阶段第二版：`train_stage3_rules.ps1`、`train_stage4_chaser.ps1`、`train_stages_134.ps1`、`start_per_stage.sh`、`at0800_switch.ps1`、`judge_0800.py`
- 整场网络：`train_full_v1.ps1`、`start_8games.sh`、`run_full_v2_eval.sh`、`run_full_v2_expert.sh`
- 过夜流水线：`queue_round6.ps1`、`night_20261214.ps1`、`overnight_pipeline_20261215.sh`、`overnight_watch.sh`
