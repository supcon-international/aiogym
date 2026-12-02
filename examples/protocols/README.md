# 运行平台协议的最小示例

在仓库根目录运行下列命令。每条命令读取同名 JSON，运行其中的测试题，将摘要打印到终端。三个示例均使用仿真设备。

```sh
.venv/bin/python -m examples.protocols.run shared_control
.venv/bin/python -m examples.protocols.run cross_scene_generalization
.venv/bin/python -m examples.protocols.run online_adaptation
```

| 配置 | 实际运行 |
|---|---|
| [共享控制](shared_control.json) | 取加热炉和 HVAC 训练题面的平均初始开度，用同一组固定开度分别控制两个场景的新跟踪题。 |
| [跨场景泛化](cross_scene_generalization.json) | 只取加热炉训练题面的平均初始开度，登记 HVAC 为开发场景，在留出的反应釜上直接评分。 |
| [在线适配](online_adaptation.json) | 在历史三水箱变体 20000000 上，两份相同的液位反馈控制器各运行 12 拍。一份始终使用名义 V12 阀系数，另一份根据泵阀指令和测量在线辨识该系数。 |

前两份示例采用两个动作都在 0–1 范围内的场景。固定开度基线只用训练工况设定来拟合，测试时原样复用。在线示例控制器从名义阀系数启动，因此设备清单的训练和开发部分留空。配置中的三水箱截面积与阀系数交给仿真器；控制器读取液位、目标和流量观测。

### 查看在线适配曲线

```sh
.venv/bin/python -m examples.protocols.run online_adaptation --output runs/_scratch/three-tank-adaptation
```

打开输出目录中的 `adaptation-curve.png`。横轴的 0、3、6、9、12 是各控制器已与接手设备交互的拍数。纵轴是独立评分的平均绝对液位误差（毫米），越低越好。第 0 拍给出接手水平。沿一条线读出适配进展，在同一拍比较两条线可以读出在线辨识与固定系数相差多少毫米。原始点值也在 `result["adaptation_curve"]`。

每个点都用同一台仿真设备的独立副本完成两道留出题，分别为设定值跟踪（种子 1101）和旁路抗扰（种子 1102），每题 600 拍。评分时使用检查点的控制器副本，每题重置短期状态，关闭参数学习。评分轨迹不会回流到适配过程，评分步数另计。各题按三槽、全时段计算平均绝对误差，两题等权。设备未达到该步数，或有评分工况发生联锁、提前截断时，该点留空。

## 接入自己的控制器

```python
from aiogym import evaluate

result = evaluate(
    protocol="examples/protocols/shared_control.json",
    policies={"my_controller": policy},
)
print(result["summary"])
```

`protocol` 可传 JSON 路径或已解析的字典。默认结果留在内存中。指定 `output` 为新的或空的目录后，会保存包含协议配置、摘要和逐工况结果的 `protocol.json`。已有单场景仍用 `evaluate(env=env, policies=..., seeds=...)`。

### 比较两个控制器

把两个控制器传给同一次评测，可以在 `result["comparison"]` 读取逐控制器对照表。指定输出目录还会生成 `comparison.md` 和静态差距图 `comparison.png`。

```python
result = evaluate(
    protocol="examples/protocols/online_adaptation.json",
    policies={"GRU": gru_adapter, "MPC": mpc_adapter},
    reference_policy="MPC",
    output=output_directory,
)
```

`reference_policy` 指定差值的参照，省略时取传入的首个控制器。液位差值按本控制器误差减去参照误差计算，正数表示多偏了多少毫米。成功率差值以百分点表示，正数表示达标率更高。相对自身冻结版的改善另列，正数表示适配减少了误差。

共享控制和跨场景泛化的摘要列出各场景的安全完成率、控制成功率及场景等权平均值。在线摘要按设备和交互步数列出联锁数、各受控量的误差和相对自身冻结副本的改善。三水箱另给出三槽等权全程平均绝对液位误差，单位为毫米；若评分提前联锁或预算截断，对应全程误差留空。完整评分轨迹在 `result["cases"]` 中。

控制器提供 `reset(seed=None)`、`act(observation, context)`、`metadata()`。在线适配时，评测器每次与设备交互后调用 `observe(*, observation, action, reward, next_observation, terminated, truncated)`，更新频率由算法决定。需要探测动作时可单独实现 `act_adapting(observation, context)`。评分副本只使用 `act`，每题重置短期状态；副本通过深拷贝或控制器自己的 `snapshot()` 创建。

训练和开发划分登记模型此前使用的场景或设备。接入已有权重时，应在 `metadata()` 中登记权重版本并核对其训练来源。使用函数式策略时应保持函数无状态。持有可变参数或记忆的控制器需确保评分副本拥有独立状态，并将在线参数更新放在 `observe()` 中。
