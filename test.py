# 导入操作系统路径处理模块，用来拼接文件路径
import os

# 导入 json 模块，用来读取保存好的设备属性 json 文件
import json

# 导入数学模块（这段代码里其实暂时没有明显用到，但保留也没问题）
import math

# 导入 Qiskit Aer 中的噪声建模模块
import qiskit_aer.noise as noise

# 导入 datetime，用来指定设备属性对应的日期
from datetime import datetime


# 设备属性文件所在的文件夹路径
device_properties_folder = './device_properties/ibm/ibm_fez'

# 指定要读取哪一天的设备属性
date = datetime(2025, 10, 19)

# 按照“设备名_日期.json”的格式拼接出完整 json 文件路径
json_path = os.path.join(
    device_properties_folder,
    f'ibm_fez_{date.strftime("%Y-%m-%d")}.json'
)

# 以只读模式打开 json 文件，编码格式为 utf-8
with open(json_path, 'r', encoding='utf-8') as f:
    # 从 json 文件中读取内容
    # 这里假设 json 中保存的是一个长度为 2 的列表/元组：
    # 第一个元素是 props_dict（设备属性）
    # 第二个元素是 conf_dict（设备配置）
    props_dict, conf_dict = json.load(f)

# 打印读取成功的信息以及文件路径
print('props_dict loaded from json:', json_path)


# 定义一个函数：把不同时间单位统一转换成“秒”
def _unit_to_seconds(value, unit):
    # 把单位转成小写；如果 unit 是 None，就先变成空字符串
    unit = (unit or '').lower()

    # 定义不同时间单位到秒的换算比例
    scale = {
        's': 1.0,      # 秒
        'ms': 1e-3,    # 毫秒
        'us': 1e-6,    # 微秒
        'ns': 1e-9,    # 纳秒
        'ps': 1e-12,   # 皮秒
    }.get(unit, 1.0)   # 如果没匹配到单位，默认按秒处理

    # 返回换算成秒后的浮点数
    return float(value) * scale


# 定义一个函数：从 props_dict 中提取每个 qubit 的 T1、T2 和读出误差参数
def _extract_qubit_params(props_dict):
    # 保存每个 qubit 的 T1，格式如 {0: xxx, 1: xxx, ...}
    t1 = {}

    # 保存每个 qubit 的 T2
    t2 = {}

    # 保存每个 qubit 的 prob_meas0_prep1
    # 含义：本来制备的是 |1>，结果测成了 0 的概率
    p01 = {}

    # 保存每个 qubit 的 prob_meas1_prep0
    # 含义：本来制备的是 |0>，结果测成了 1 的概率
    p10 = {}

    # 遍历 props_dict 中的 qubits 字段
    # 其中每个 qubit 对应一个参数列表
    for qi, qitems in enumerate(props_dict.get('qubits', [])):
        # 遍历当前 qubit 的每个参数项
        for item in qitems:
            # 取出参数名
            name = item.get('name')

            # 取出参数值
            value = item.get('value')

            # 取出参数单位
            unit = item.get('unit')

            # 如果这个参数是 T1
            if name == 'T1':
                # 转换为秒后存到 t1 字典
                t1[qi] = _unit_to_seconds(value, unit)

            # 如果这个参数是 T2
            elif name == 'T2':
                # 转换为秒后存到 t2 字典
                t2[qi] = _unit_to_seconds(value, unit)

            # 如果这个参数是 prob_meas0_prep1
            elif name == 'prob_meas0_prep1':
                # 转成浮点数存入 p01
                p01[qi] = float(value)

            # 如果这个参数是 prob_meas1_prep0
            elif name == 'prob_meas1_prep0':
                # 转成浮点数存入 p10
                p10[qi] = float(value)

    # 返回提取出的四类参数
    return t1, t2, p01, p10


# 定义主函数：根据 props_dict 手工构建完整噪声模型
def build_full_noise_model_from_props_dict(props_dict):
    # 创建一个空的 NoiseModel 对象
    nm_local = noise.NoiseModel()

    # 提取每个 qubit 的 T1、T2、读出误差参数
    t1, t2, p01, p10 = _extract_qubit_params(props_dict)

    # ---------------------------
    # 1) 添加读出误差（Readout Error）
    # ---------------------------

    # 获取 qubit 的总数
    num_q = len(props_dict.get('qubits', []))

    # 对每个 qubit 分别添加读出误差
    for q in range(num_q):
        # 取出该 qubit 的 p01（默认 0），并裁剪到 [0,1] 范围内
        a = float(max(0.0, min(1.0, p01.get(q, 0.0))))

        # 取出该 qubit 的 p10（默认 0），并裁剪到 [0,1] 范围内
        b = float(max(0.0, min(1.0, p10.get(q, 0.0))))

        # 构造读出误差矩阵
        # 当前写法表示：
        # [[P(测0|真0), P(测1|真0)],
        #  [P(测0|真1), P(测1|真1)]]
        #
        # 注意：这里 a、b 的位置要和你前面变量含义保持一致
        ro = noise.ReadoutError([[1 - a, a], [b, 1 - b]])

        # 把这个读出误差加到第 q 个 qubit 上
        nm_local.add_readout_error(ro, [q])

    # ---------------------------
    # 2) 为每个门添加量子误差
    #    包括 gate_error 和 thermal relaxation error
    # ---------------------------

    # 遍历设备属性中的所有门
    for g in props_dict.get('gates', []):
        # 取出门的名字，比如 'x'、'sx'、'cx' 等
        gate_name = g.get('gate')

        # 取出这个门作用的 qubit 列表，比如 [0] 或 [1, 2]
        qubits = g.get('qubits', [])

        # 这个门作用的 qubit 数，也就是几比特门
        n = len(qubits)

        # 如果这个门没有作用到任何 qubit，直接跳过
        if n == 0:
            continue

        # 把门参数列表转成字典，方便按名字访问
        # 例如 params['gate_error']、params['gate_length']
        params = {p.get('name'): p for p in g.get('parameters', [])}

        # 默认门误差概率为 0
        p_gate = 0.0

        # 如果门参数中存在 gate_error
        if 'gate_error' in params:
            # 读取 gate_error 的值
            p_gate = float(params['gate_error'].get('value', 0.0))

        # 把门误差概率裁剪到 [0,1] 范围
        p_gate = max(0.0, min(1.0, p_gate))

        # 如果门误差大于 0，则构造 n 比特退极化误差
        # 否则 dep 设为 None
        dep = noise.depolarizing_error(p_gate, n) if p_gate > 0 else None

        # 默认门时长 tau 为 0 秒
        tau = 0.0

        # 如果存在 gate_length 参数
        if 'gate_length' in params:
            # 读取门时长并转换成秒
            tau = _unit_to_seconds(
                params['gate_length'].get('value', 0.0),
                params['gate_length'].get('unit')
            )

        # 先把热弛豫误差初始化为空
        tr = None

        # 只有门时长大于 0 时，才有必要构造热弛豫误差
        if tau > 0:
            # 用来保存这个门涉及到的每个 qubit 的单比特热弛豫误差
            tr_list = []

            # 遍历该门作用到的每个 qubit
            for q in qubits:
                # 取出该 qubit 的 T1
                tq1 = t1.get(q)

                # 取出该 qubit 的 T2
                tq2 = t2.get(q)

                # 如果 T1/T2 缺失，或者数值不合法，就放弃构造热弛豫误差
                if tq1 is None or tq2 is None or tq1 <= 0 or tq2 <= 0:
                    tr_list = []
                    break

                # 为了满足物理约束，强制保证 T2 <= 2*T1
                tq2 = min(tq2, 2.0 * tq1)

                # 根据 T1、T2 和门时长 tau 构造单比特热弛豫误差
                # excited_state_population=0.0 表示环境平衡激发态占据近似为 0
                tr1 = noise.thermal_relaxation_error(
                    tq1,
                    tq2,
                    tau,
                    excited_state_population=0.0
                )

                # 把该 qubit 的热弛豫误差加入列表
                tr_list.append(tr1)

            # 如果成功构造出了热弛豫误差列表
            if tr_list:
                # 先取第一个 qubit 的热弛豫误差
                tr = tr_list[0]

                # 如果是双比特或多比特门，就把多个单比特误差张量展开成多比特误差
                for e in tr_list[1:]:
                    tr = tr.expand(e)

        # 初始化最终量子误差对象
        qerr = None

        # 如果同时有退极化误差和热弛豫误差
        if dep is not None and tr is not None:
            # 把两种误差复合起来
            qerr = dep.compose(tr)

        # 如果只有退极化误差
        elif dep is not None:
            qerr = dep

        # 如果只有热弛豫误差
        elif tr is not None:
            qerr = tr

        # 如果成功构造了量子误差，并且门名存在
        if qerr is not None and gate_name is not None:
            # 把这个误差绑定到对应门名和对应 qubits 上
            nm_local.add_quantum_error(qerr, gate_name, qubits)

    # 返回构造好的完整噪声模型
    return nm_local


# 调用函数，根据 props_dict 构建噪声模型
nm = build_full_noise_model_from_props_dict(props_dict)

# 打印噪声模型中一共包含多少个误差项
print('Full model errors:', len(nm.to_dict().get('errors', [])))