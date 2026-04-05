import datetime
import numpy as np
import math

def get_braket_device_qubit_edge_info(device=None, dev_properties=None,
                                      device_name=None):
    # 根据 Braket 设备名称，提取单比特/双比特校准数据，
    # 以及“代码里的门名”到“设备属性字段名”的映射关系。
    # 之所以要分设备写，是因为不同 Braket 设备的 properties 结构不完全一致。
    # 参数：
    #   device: Braket 设备对象，可选
    #   dev_properties: 设备属性对象，可选
    #   device_name: 设备名称，用于区分不同厂商/设备的属性结构

    # 如果传入了 device，则直接从 device 中读取 properties
    # 这样外部只传 device 也能工作
    if device:
        dev_properties = device.properties

    # 对 OQC Lucy 设备的属性解析
    if device_name == 'oqc_lucy':
        # OQC 的校准数据在 provider.properties 里
        calibration_data = dev_properties.provider.properties
        # 单比特校准信息
        one_qubit_data = calibration_data['one_qubit']
        # 双比特校准信息
        two_qubit_data = calibration_data['two_qubit']
        # 代码中双比特门名到设备字段名的映射
        gate_names_2q = {'ecr': 'fCX'}
        # 代码中单比特门名到设备字段名的映射
        # 这里 rz 没有对应误差字段，因此用 None 表示
        gate_names_1q = {'rz': None, 'x': 'fRB', 'v': 'fRB'}

    # 对 Rigetti Aspen M3 设备的属性解析
    elif device_name == 'rigetti_aspen_m_3':
        # Rigetti 的校准数据在 provider.specs 里
        calibration_data = dev_properties.provider.specs
        # 单比特校准信息
        one_qubit_data = calibration_data['1Q']
        # 双比特校准信息
        two_qubit_data = calibration_data['2Q']
        # 双比特门字段映射
        gate_names_2q = {'cphaseshift': 'fCPHASE', 'xy': 'fXY', 'cz': 'fCZ'} 
        # 单比特门字段映射
        gate_names_1q = {'rx': 'f1QRB', 'rz': None}

    # 对 IonQ Harmony 设备的属性解析
    elif device_name == 'ionq_harmony':
        # IonQ 设备 qubit 数
        qubit_count = dev_properties.paradigm.qubitCount
        # 保真度信息
        fidelities = dev_properties.provider.fidelity
        # 时间信息
        timings = dev_properties.provider.timing

        # 构造统一格式的单比特数据字典：
        # 每个 qubit 都有 1Q 门保真度、读出保真度、T1、T2
        one_qubit_data = {
            str(i): {
                '1Q': fidelities['1Q']['mean'],
                'fRO': fidelities['spam']['mean'],
                'T1': timings['T1'],
                'T2': timings['T2']
            }
            for i in range(qubit_count)
        }

        # 构造统一格式的双比特数据字典：
        # 任意两个不同 qubit 之间都给一个 2Q 平均保真度
        two_qubit_data = {
            f'{i}-{j}': {'2Q': fidelities['2Q']['mean']}
            for i in range(qubit_count) for j in range(qubit_count)
            if i != j
        }

        # 单比特门映射
        gate_names_1q = {'GPI': '1Q', 'GPI2': '1Q'}
        # 双比特门映射
        gate_names_2q = {'MS': '2Q'}

    # 若设备名称未适配，则报错
    else:
        raise ValueError(f'Device {device_name} not supported!')
        
    # 返回：
    #   one_qubit_data: 单比特校准数据
    #   two_qubit_data: 双比特校准数据
    #   gate_names_2q: 双比特门名到设备字段名的映射
    #   gate_names_1q: 单比特门名到设备字段名的映射
    return one_qubit_data, two_qubit_data, gate_names_2q, gate_names_1q


def get_braket_device_qubit_inds(one_qubit_data):
    # 从单比特数据字典的 key 中提取 qubit 编号
    # key 原本通常是字符串，需要转成 int
    qubit_indices = [int(i) for i in list(one_qubit_data.keys())]

    # 排序，保证后续使用时顺序稳定
    qubit_indices.sort()
    
    # 返回排序后的 qubit 编号列表
    return qubit_indices


def get_braket_device_connectivity(device, qubit_inds, dev_properties=None):
    # 获取 Braket 设备的连通图信息
    # 返回两种表示：
    #   connectivity: 邻接表字典
    #   coupling_map: 边列表

    # 若未显式传入设备属性，则从 device 中取
    if dev_properties is None:
        dev_properties = device.properties
    
    # 读取原始连通图
    connectivity_raw = dev_properties.paradigm.connectivity.connectivityGraph
    fully_connected = False

    # 某些设备会提供 fullyConnected 字段，表示是否全连接
    if 'fullyConnected' in dir(dev_properties.paradigm.connectivity):
        fully_connected = dev_properties.paradigm.connectivity.fullyConnected
    
    # 如果设备是全连接，则手动构造全连接图
    if fully_connected:
        connectivity_raw = {
            str(qubit): [str(q) for q in qubit_inds if q != qubit]
            for qubit in qubit_inds
        }

    # 取原始连通图中的 key
    keys = list(connectivity_raw.keys())

    # 初始化最终邻接表
    connectivity = dict()
    
    # 为每个 qubit 构造其邻接点列表
    for qubit in qubit_inds:
        connectivity[qubit] = []
        
        # 若该 qubit 在原始连通图中出现，则将其邻接点转为 int
        if str(qubit) in connectivity_raw.keys():
            connectivity[qubit] = [int(j) for j in connectivity_raw[str(qubit)]]

    # 更新 key 列表
    keys = list(connectivity.keys())

    # 将邻接表展开成边列表
    coupling_map = [(i, j) for i in keys for j in connectivity[i]]
    
    return connectivity, coupling_map


def get_braket_device_native_gates(device, dev_properties=None):
    # 获取 Braket 设备的原生门集合，并按单比特/双比特分类
    if dev_properties is None:
        dev_properties = device.properties

    # 当前需要手工指定每种门作用的 qubit 数
    gate_num_qubits = {'ecr': 2, 'cx': 2, 'rx': 1, 'rz': 1, 'v': 1, 'x': 1,
                       'xy': 2, 'cz': 2, 'cphaseshift': 2, 'gpi': 1, 'gpi2': 1,
                       'ms': 2}

    # 原始原生门集合
    native_gates_raw = dev_properties.paradigm.nativeGateSet

    # 如果含有恒等门 i，则去掉
    if 'i' in native_gates_raw:
        native_gates_raw.remove('i')

    # basis_gates[0] 存单比特门，basis_gates[1] 存双比特门
    basis_gates = [[], []]

    # 按照门作用的 qubit 数分类加入
    for gate in native_gates_raw:
        basis_gates[gate_num_qubits[gate.lower()] - 1].append(gate.lower())

    return basis_gates


def get_braket_device_gate_num_params(basis_gates):
    # 获取各个原生门所含参数个数
    # 当前采用手工写死的方式
    gates_parameters = {'rz': 1, 'cx': 0, 'sx': 0, 'x': 0, 'y': 0, 'z': 0,
                        'cz': 0, 'h': 0, 'rx': 1, 'ry': 1, 'ecr': 0,
                        'v': 0, 'xy': 1, 'cphaseshift': 1, 'gpi': 1,
                        'gpi2': 1, 'ms': 3}    

    # 对单比特门和双比特门分别生成参数个数列表
    gate_params = [
        [gates_parameters[gate] for gate in basis_gates[i]]
        for i in range(2)
    ]

    return gate_params


def get_braket_device_coherence_times(one_qubit_data, qubit_indices):
    # 读取每个 qubit 的 T1 时间
    t1_times = {
        qubit: one_qubit_data[str(qubit)]['T1']
        for qubit in qubit_indices
    }

    # 读取每个 qubit 的 T2 时间
    t2_times = {
        qubit: one_qubit_data[str(qubit)]['T2']
        for qubit in qubit_indices
    }

    # 返回 T1 / T2 字典
    return t1_times, t2_times


def get_braket_device_1q_succ_probs(qubit_indices, one_qubit_data, gate_names_1q):
    # 计算每个 qubit 上单比特门的成功率
    # 返回结构：one_qubit_gate_succ_probs[qubit][gate] = success_prob
    one_qubit_gate_succ_probs = dict()

    for qubit in qubit_indices:
        one_qubit_gate_succ_probs[qubit] = dict()

        for gate, gate_error_name in gate_names_1q.items():
            # 若某门没有显式误差字段（例如虚拟 rz），默认成功率设为 1.0
            if gate_error_name is None:
                one_qubit_gate_succ_probs[qubit][gate] = 1.0
            else:
                # 否则直接从设备数据中读取对应字段
                one_qubit_gate_succ_probs[qubit][gate] = one_qubit_data[str(qubit)][gate_error_name]

    return one_qubit_gate_succ_probs
    
    
def get_braket_device_2q_succ_probs(connectivity, qubit_indices, basis_gates, gate_names_2q,
                                    two_qubit_data, symmetric=False):
    # 计算每条物理边上、每种双比特门的成功率
    # 返回结构：two_qubit_gate_succ_probs[q0][gate][q1] = success_prob
    two_qubit_gate_succ_probs = dict()
    
    for idx, qubit in enumerate(qubit_indices):
        # 初始化当前 qubit 的双比特门字典
        two_qubit_gate_succ_probs[qubit] = dict()
        
        for gate in basis_gates[1]:
            # 初始化当前 qubit 上该双比特门的目标 qubit 字典
            two_qubit_gate_succ_probs[qubit][gate] = dict()

            # 若当前 qubit 在连通图中存在，则遍历其相邻 qubit
            if qubit in connectivity.keys():
                for paired_qubit in connectivity[qubit]:
                    try:
                        # 尝试按 qubit-paired_qubit 的方向读取门保真度
                        curr_gate_fid = two_qubit_data[f'{qubit}-{paired_qubit}'][gate_names_2q[gate]]
                    except KeyError:
                        # 若没有该方向的数据，则先设为 0
                        curr_gate_fid = 0
                        
                    # 若允许边对称，且当前方向没读到，则尝试反方向
                    if symmetric and curr_gate_fid == 0:
                        try:
                            curr_gate_fid = two_qubit_data[f'{paired_qubit}-{qubit}'][gate_names_2q[gate]]
                        except KeyError:
                            pass                       

                    # 保存该边上该双比特门的成功率
                    two_qubit_gate_succ_probs[qubit][gate][paired_qubit] = curr_gate_fid

    return two_qubit_gate_succ_probs
    
    
def get_braket_device_readout_probs(one_qubit_data, qubit_inds):
    # 获取每个 qubit 的读出成功率 fRO
    readout_probs = {qubit: one_qubit_data[str(qubit)]['fRO'] for qubit in qubit_inds}
    
    return readout_probs


def get_braket_device_gate_times(qubit_inds, connectivity, one_qubit_data,
                                 two_qubit_data, basis_gates):
    # 获取门时长信息
    # 当前 Braket 设备数据中没有统一 gate time，因此这里用固定占位值
    gate_times = dict()
    
    # 初始化每个 qubit 的 gate_times 字典
    for qubit in qubit_inds:
        gate_times[qubit] = dict()
    
    # 单比特门统一设为 0.01
    for gate in basis_gates[0]:
        for qubit in qubit_inds:
            gate_times[qubit][gate] = 0.01 # no gate times in device data right now

    # 双比特门统一设为 0.1，并按边记录
    for qubit in qubit_inds:
        for gate in basis_gates[1]:
            gate_times[qubit][gate] = dict()

            for paired_qubit in connectivity[qubit]:
                gate_times[qubit][gate][paired_qubit] = 0.1 # no gate times right now   
                
    return gate_times


def extract_properties_from_braket_device(device_name, device=None,
                                          dev_properties=None,
                                          symmetric=False):
    # 统一封装：从 Braket 设备对象中提取后续电路生成所需的全部设备属性

    # 先读取底层校准数据与门名字段映射
    (
        one_qubit_data, two_qubit_data, gate_names_2q, gate_names_1q
    ) = get_braket_device_qubit_edge_info(device, dev_properties, device_name)

    # 获取 qubit 编号列表
    qubit_indices = get_braket_device_qubit_inds(one_qubit_data)
    # 获取连通图与边列表
    connectivity, coupling_map = get_braket_device_connectivity(device, qubit_indices, dev_properties)
    # 获取原生门集合
    basis_gates = get_braket_device_native_gates(device, dev_properties)
    
    # 获取门参数个数
    gate_num_params = get_braket_device_gate_num_params(basis_gates)
    
    # 获取 T1 / T2
    t1_times, t2_times = get_braket_device_coherence_times(one_qubit_data, qubit_indices)

    # 获取门时长
    gate_times = get_braket_device_gate_times(qubit_indices, connectivity,
                                              one_qubit_data, two_qubit_data, basis_gates)
    
    # 获取双比特门成功率
    two_qubit_gate_succ_probs = get_braket_device_2q_succ_probs(connectivity, qubit_indices,
                                                                basis_gates, gate_names_2q,
                                                                two_qubit_data, symmetric)

    # 获取单比特门成功率
    one_qubit_gate_succ_probs = get_braket_device_1q_succ_probs(
        qubit_indices, one_qubit_data, gate_names_1q
    )

    # 获取读出成功率
    readout_probs = get_braket_device_readout_probs(one_qubit_data, qubit_indices)
    
    # 设备 qubit 总数
    num_device_qubits = len(qubit_indices)
    
    # 返回统一格式的设备属性
    return (
        num_device_qubits, connectivity, t1_times, t2_times, readout_probs, basis_gates,
        gate_num_params, gate_times, two_qubit_gate_succ_probs, one_qubit_gate_succ_probs,
        qubit_indices
    )




def _ibm_unit_to_seconds(value, unit):
    """
    将 IBM JSON 中带单位的时间数值统一换算为“秒”。

    与“尽量贴近原版行为”的原则一致：
    - 原版 properties.t1(...) / properties.gate_length(...) 返回的是可直接使用的数值，
      不会出现“未知单位也悄悄继续算”的情况。
    - 因此这里如果遇到不支持的单位，直接报错，而不是默认按秒处理。
    """
    unit = (unit or '').lower()

    scale_map = {
        's': 1.0,
        'ms': 1e-3,
        'us': 1e-6,
        'ns': 1e-9,
        'ps': 1e-12,
    }

    if unit not in scale_map:
        raise ValueError(f"Unsupported time unit: {unit}")

    return float(value) * scale_map[unit]


def _ibm_get_qubit_param(props_dict, qubit_index, param_name):
    """
    从 props_dict['qubits'][qubit_index] 中查找指定名字的参数项。

    例如：
    - param_name = 'T1'
    - param_name = 'T2'
    - param_name = 'readout_error'

    与原版尽量一致：
    - 原版直接 properties.t1(i)、properties.t2(i)、properties.readout_error(i)
    - 默认这些数据应当存在
    - 因此这里如果 qubit 越界或参数不存在，直接报错
    """
    qubits_data = props_dict.get('qubits', [])

    if qubit_index >= len(qubits_data):
        raise IndexError(
            f"qubit_index {qubit_index} out of range for props_dict['qubits'] "
            f"(len={len(qubits_data)})"
        )

    for item in qubits_data[qubit_index]:
        if item.get('name') == param_name:
            return item

    raise ValueError(
        f"Cannot find qubit parameter '{param_name}' for qubit {qubit_index}"
    )


def _ibm_get_gate_param_map(props_dict, gate_name, qubits):
    """
    在 props_dict['gates'] 中查找 gate_name 作用在 qubits 上的那一项，
    返回一个 {参数名: 参数字典} 的映射。

    例如返回：
    {
        'gate_error': {...},
        'gate_length': {...}
    }

    与原版尽量一致：
    - 原版是直接 properties.gate_error(gate, [i]) / properties.gate_error(gate, [i, j])
    - 原版没有显式“正反向都试一次”的容错逻辑
    - 因此这里只按给定顺序精确匹配 qubits
    - 找不到就报错
    """
    q = tuple(qubits)

    for g in props_dict.get('gates', []):
        if g.get('gate') != gate_name:
            continue

        gq = tuple(g.get('qubits', []))
        if gq == q:
            return {p.get('name'): p for p in g.get('parameters', [])}

    raise ValueError(
        f"Cannot find gate entry for gate '{gate_name}' on qubits {list(qubits)} "
        f"in props_dict['gates']"
    )


def _ibm_infer_gate_width(props_dict, gate_name):
    """
    根据 props_dict['gates'] 中已有记录推断 gate_name 是 1 比特门还是 2 比特门。

    与原版尽量一致：
    - 原版通过 properties.gate_property(gate) 的 key 长度推断门宽度
    - 原版没有“猜测 gate_name 属于 1q 还是 2q”的兜底逻辑
    - 因此这里只从 JSON 真实记录中推断，查不到就报错
    """
    for g in props_dict.get('gates', []):
        if g.get('gate') == gate_name:
            qubits = g.get('qubits', [])
            if qubits:
                return len(qubits)

    raise ValueError(
        f"Cannot infer gate width for gate '{gate_name}' from props_dict['gates']"
    )


def extract_properties_from_ibm_device(device_name, props_dict, basis_gates_raw, coupling_map, num_device_qubits):
    """
    使用本地 JSON 的 props_dict + 外部传入的 basis_gates_raw / coupling_map / num_device_qubits，
    生成与原 extract_properties_from_ibm_device 尽量一致的返回结构。

    参数说明：
    - device_name: 设备名；这里主要是为了保持接口形式，函数内部不依赖它做核心逻辑
    - props_dict: 从本地 JSON 读取出来的 IBM backend properties 字典
    - basis_gates_raw: 原始 basis_gates，一般从 conf_dict['basis_gates'] 传入
    - coupling_map: 原始 coupling_map，一般从 conf_dict['coupling_map'] 传入
    - num_device_qubits: 设备物理比特数，一般从 conf_dict['num_qubits'] 传入

    返回值结构与原版保持一致：
    (
        num_device_qubits,
        connectivity,
        t1_times,
        t2_times,
        readout_success_probs,
        basis_gates,
        gate_param_nums,
        gate_times,
        two_qubit_gate_success_probs,
        one_qubit_gate_success_probs,
        qubit_indices
    )

    这里的目标是：
    - 只把原来“从 properties 对象取值”的部分改成“从 props_dict 查询”
    - 不改变后续 device-aware 算法
    - 不新增原版没有的静默默认值逻辑
    """
    gates_parameters = {
        'rz': 1,
        'cx': 0,
        'sx': 0,
        'x': 0,
        'y': 0,
        'z': 0,
        'cz': 0,
        'h': 0,
        'rx': 1,
        'ry': 1,
        'ecr': 0,
        'rzz': 1,
    }

    # ------------------------------------------------------------
    # 1) 构造 connectivity
    # 与原版保持一致：只按照 coupling_map 中给出的方向写入
    # ------------------------------------------------------------
    connectivity = {i: [] for i in range(num_device_qubits)}

    for edge in coupling_map:
        connectivity[edge[0]].append(edge[1])

    # ------------------------------------------------------------
    # 2) 提取每个物理比特的 T1 / T2 / readout_success_prob
    # 原版：
    #   t1_times = [properties.t1(i) for i in range(num_device_qubits)]
    #   t2_times = [properties.t2(i) for i in range(num_device_qubits)]
    #   readout_success_probs = [1 - properties.readout_error(i) for i in range(num_device_qubits)]
    #
    # JSON 版：
    #   从 props_dict['qubits'][i] 中找到对应参数项
    # ------------------------------------------------------------
    t1_times = []
    t2_times = []
    readout_success_probs = []

    for i in range(num_device_qubits):
        t1_item = _ibm_get_qubit_param(props_dict, i, 'T1')
        t2_item = _ibm_get_qubit_param(props_dict, i, 'T2')
        ro_item = _ibm_get_qubit_param(props_dict, i, 'readout_error')

        t1_times.append(
            _ibm_unit_to_seconds(
                t1_item.get('value'),
                t1_item.get('unit')
            )
        )

        t2_times.append(
            _ibm_unit_to_seconds(
                t2_item.get('value'),
                t2_item.get('unit')
            )
        )

        readout_success_probs.append(
            1 - float(ro_item.get('value'))
        )

    # ------------------------------------------------------------
    # 3) 将 basis_gates_raw 按 1q / 2q 分类
    #
    # 原版逻辑：
    #   basis_gates[len(list(properties.gate_property(gate).keys())[0]) - 1].append(gate)
    #
    # JSON 版逻辑：
    #   用 _ibm_infer_gate_width(props_dict, gate) 从 JSON 记录中推断门宽度
    # ------------------------------------------------------------
    basis_gates = [[], []]
    gate_param_nums = [[], []]

    for gate in basis_gates_raw:
        gate_lower = gate.lower()
        nq = _ibm_infer_gate_width(props_dict, gate_lower)
        basis_gates[nq - 1].append(gate_lower)

    # 与原版一致：去掉 id 和 reset
    for gate_to_remove in ['id', 'reset']:
        if gate_to_remove in basis_gates[0]:
            basis_gates[0].remove(gate_to_remove)

    # ------------------------------------------------------------
    # 4) gate_param_nums
    # 与原版一致：根据 gates_parameters 查每个门有几个参数
    # ------------------------------------------------------------
    for gate in basis_gates[0] + basis_gates[1]:
        nq = _ibm_infer_gate_width(props_dict, gate)
        gate_param_nums[nq - 1].append(gates_parameters[gate])

    # ------------------------------------------------------------
    # 5) 提取 gate_times
    #
    # 原版：
    #   单比特：gate_times[i][gate] = properties.gate_length(gate, i)
    #   双比特：gate_times[i][gate][paired_qubit] = properties.gate_length(gate, [i, paired_qubit])
    #
    # JSON 版：
    #   从 props_dict['gates'] 对应记录中查 gate_length
    #
    # 与原版尽量一致：
    #   缺失就报错，不补 0
    # ------------------------------------------------------------
    gate_times = [dict() for _ in range(num_device_qubits)]

    # 单比特门 gate_length
    for gate in basis_gates[0]:
        for i in range(num_device_qubits):
            pmap = _ibm_get_gate_param_map(props_dict, gate, [i])

            if 'gate_length' not in pmap:
                raise ValueError(
                    f"Missing gate_length for gate '{gate}' on qubit {i}"
                )

            gate_times[i][gate] = _ibm_unit_to_seconds(
                pmap['gate_length'].get('value'),
                pmap['gate_length'].get('unit')
            )

    # 双比特门 gate_length
    for i in range(num_device_qubits):
        for gate in basis_gates[1]:
            gate_times[i][gate] = {}

            for paired_qubit in connectivity[i]:
                pmap = _ibm_get_gate_param_map(props_dict, gate, [i, paired_qubit])

                if 'gate_length' not in pmap:
                    raise ValueError(
                        f"Missing gate_length for gate '{gate}' on qubits {[i, paired_qubit]}"
                    )

                gate_times[i][gate][paired_qubit] = _ibm_unit_to_seconds(
                    pmap['gate_length'].get('value'),
                    pmap['gate_length'].get('unit')
                )

    # ------------------------------------------------------------
    # 6) 提取 gate_error / success prob
    #
    # 原版：
    #   2q: two_qubit_gate_success_probs = 1 - properties.gate_error(...)
    #   1q: one_qubit_gate_success_probs = properties.gate_error(...)
    #
    # 注意：
    #   原版单比特这里虽然变量名叫 success_probs，
    #   但实际存的是 gate_error，不是 success prob。
    #   为了与原版一致，这里保持这个行为不改。
    #
    # 与原版尽量一致：
    #   缺失就报错，不补默认值
    # ------------------------------------------------------------
    two_qubit_gate_success_probs = [dict() for _ in range(num_device_qubits)]
    one_qubit_gate_success_probs = [dict() for _ in range(num_device_qubits)]

    for i in range(num_device_qubits):
        # 双比特门：存 success prob = 1 - gate_error
        for gate in basis_gates[1]:
            two_qubit_gate_success_probs[i][gate] = {}

            for paired_qubit in connectivity[i]:
                pmap = _ibm_get_gate_param_map(props_dict, gate, [i, paired_qubit])

                if 'gate_error' not in pmap:
                    raise ValueError(
                        f"Missing gate_error for gate '{gate}' on qubits {[i, paired_qubit]}"
                    )

                gate_error = float(pmap['gate_error'].get('value'))
                two_qubit_gate_success_probs[i][gate][paired_qubit] = 1 - gate_error

        # 单比特门：保持原版行为，直接存 gate_error
        for gate in basis_gates[0]:
            pmap = _ibm_get_gate_param_map(props_dict, gate, [i])

            if 'gate_error' not in pmap:
                raise ValueError(
                    f"Missing gate_error for gate '{gate}' on qubit {i}"
                )

            gate_error = float(pmap['gate_error'].get('value'))
            one_qubit_gate_success_probs[i][gate] = gate_error

    # ------------------------------------------------------------
    # 7) qubit_indices
    # 与原版一致
    # ------------------------------------------------------------
    qubit_indices = [i for i in range(num_device_qubits)]

    # ------------------------------------------------------------
    # 8) 返回值结构保持与原版一致
    # ------------------------------------------------------------
    return (
        num_device_qubits,
        connectivity,
        t1_times,
        t2_times,
        readout_success_probs,
        basis_gates,
        gate_param_nums,
        gate_times,
        two_qubit_gate_success_probs,
        one_qubit_gate_success_probs,
        qubit_indices
    )

def generate_qubit_mappings(connectivity, num_device_qubits, num_qubits, qubit_inds, num_trials):
    # 随机生成若干候选“逻辑 qubit -> 物理 qubit”映射
    qubit_mappings = []
    mapping_edges = []

    # 按物理 qubit 的连通度生成起始点采样概率：
    # 连通度越高，越容易被选为映射起点
    sample_probs_connectivity = np.exp(
        [
            len(connectivity[qubit_inds[i]])
            for i in range(num_device_qubits)
        ]
    ).astype(np.float32)

    # 归一化成概率分布
    sample_probs_connectivity /= np.sum(sample_probs_connectivity)

    # 进行 num_trials 次尝试
    for i in range(num_trials):
        curr_mapping = []
        # 先随机选一个起始物理 qubit
        curr_mapping.append(
            np.random.choice(qubit_inds, p=sample_probs_connectivity)
        )

        mapping_found = True

        # 逐步从当前已选节点的邻居中扩展，直到凑满 num_qubits 个物理 qubit
        while len(curr_mapping) < num_qubits:
            qubit_added = False

            # 随机打乱当前已选 qubit 顺序进行扩展
            for selected_qubit in np.random.permutation(curr_mapping):
                # 再随机打乱其邻居顺序
                for connected_qubit in np.random.permutation(connectivity[selected_qubit]):
                    # 若该邻居尚未加入当前映射，则加入
                    if connected_qubit not in curr_mapping:
                        qubit_added = True
                        curr_mapping.append(connected_qubit)
                        break
                        
                if qubit_added:
                    break

            # 若本轮无法继续扩展，则映射失败
            if not qubit_added:
                mapping_found = False
                break

        # 若成功且未重复，则保存该映射
        if mapping_found and curr_mapping not in qubit_mappings:
            qubit_mappings.append(curr_mapping)   
            # 提取该映射内部所有有效边
            curr_edges = [[[qubit, paired_qubit]
                           for paired_qubit in connectivity[qubit] if paired_qubit in curr_mapping]
                          for qubit in curr_mapping]
    
            mapping_edges.append([i for j in curr_edges for i in j])

    return qubit_mappings, mapping_edges


def compute_mappings_quality(mappings, edges, t1_times, t2_times, meas_succ_probs, ent_succ_probs, gate_times,
                             num_meas_qubits, coherence_times, two_qubit_gates):
    # 计算每个候选映射的质量分数
    mappings_quality = []
    
    for i in range(len(mappings)):
        # 当前映射中所有边上双比特门成功率的平均值
        curr_cnot_succ_prob = np.mean([[ent_succ_probs[e[0]][gate][e[1]] for e in edges[i]]
                                       for gate in two_qubit_gates])

        # 当前映射中 qubit 的平均相干时间
        curr_coherence_time = np.mean([coherence_times[q] for q in mappings[i]])

        # 当前映射中，读出成功率最高的 num_meas_qubits 个 qubit 的平均读出成功率
        curr_readout_succ_prob = np.mean(np.sort([meas_succ_probs[sel_qubit]
                                                  for sel_qubit in mappings[i]])[-1 * num_meas_qubits:])

        # 当前映射中双比特门时长的平均值
        curr_cnot_time = np.mean([[gate_times[e[0]][gate][e[1]] for e in edges[i]]
                                 for gate in two_qubit_gates])
        
        # 综合质量分数
        mappings_quality.append(curr_cnot_succ_prob * curr_readout_succ_prob * (curr_coherence_time / curr_cnot_time))
    
    # 转为 numpy 数组
    mappings_quality = np.array(mappings_quality)

    # 平移到最小值为 0
    mappings_quality -= np.min(mappings_quality)

    # 归一化到近似 [0, 1]
    mappings_quality /= (np.max(mappings_quality) + 1e-5)
        
    return mappings_quality


def generate_softmax_dist(values, temp):
    """
    Return the softmax distribution corresponding to the values and temperature passed in.
    """
    # 按给定温度 temp 计算 softmax 分布
    logits = np.divide(values, temp)

    # 为数值稳定性减去最大值
    logits -= np.max(logits)

    # 指数化
    raw_probs = np.exp(logits)
    
    # 归一化后返回概率分布
    return raw_probs / np.sum(raw_probs)


def find_qubit_placement(circ_gates, gate_params, new_gate, num_gates_on_qubits, coherence_times, temp, use_coherence=False):
    """
    Find a qubit placement for a new 1 qubit gate.
    """
    # 为新单比特门选择一个逻辑 qubit 放置位置
    num_qubits = len(num_gates_on_qubits)

    # 对相干时间做一个归一化
    normalized_coherence_times = np.array(coherence_times) / (np.std(coherence_times) + 1e-6)
    
    # 若考虑相干时间，则更偏向选择“当前门少且相干时间长”的 qubit
    if use_coherence:
        probs_dist = generate_softmax_dist(np.divide(-1 * np.array(num_gates_on_qubits), normalized_coherence_times), temp)
    else:
        # 否则只按当前每个 qubit 上门数均衡来采样
        probs_dist = generate_softmax_dist(-1 * np.array(num_gates_on_qubits), temp)
        
    # 防止出现全 0 概率
    probs_dist += 1e-5
    probs_dist /= np.sum(probs_dist)
    
    # 记录每个逻辑 qubit 上最近一次放置的门，避免重复门连续出现
    last_gates_on_qubits = [None for i in range(num_qubits)]
    
    for i in range(len(gate_params)):
        for j in range(len(gate_params[i])):
            last_gates_on_qubits[gate_params[i][j]] = circ_gates[i]

    # 记录哪些位置已经尝试过
    tried_placements = np.array([False for i in range(num_qubits)])
    chosen_placement = None
    
    # 不断尝试采样，直到找到合法位置或全部失败
    while (True):
        placement = np.random.choice(num_qubits, p=probs_dist)
        
        # 若该位置上一次的门不是当前新门，则接受
        if new_gate != last_gates_on_qubits[placement]:
            chosen_placement = placement
            break
        
        # 否则将其标记为已尝试
        tried_placements[placement] = True
        
        # 并把该位置概率清零
        probs_dist[placement] = 0
        
        # 若全部位置都已尝试，则退出
        if np.all(tried_placements):
            break
        
        # 重新归一化
        probs_dist /= np.sum(probs_dist)
    
    return chosen_placement


def find_edge_placement(circ_gates, gate_params, new_gate, edges, num_gates_on_qubits,
                        edge_success_rates, temp):
    """
    Find an edge placement for a new 2 qubit gate.
    """
    # 为新的双比特门选择一条逻辑边进行放置
    num_edges = len(edge_success_rates)
    num_qubits = len(num_gates_on_qubits)

    # 计算每条边两端 qubit 当前门数的平均值
    average_gates_for_edges = [np.mean([num_gates_on_qubits[e[0]], num_gates_on_qubits[e[1]]]) for e in edges]
    extra_gates_for_edges = []
    
    # 计算每条边两端 qubit 的负载不均衡程度
    for i in range(num_edges):
        extra_gates_for_edges.append(
            max(num_gates_on_qubits[edges[i][0]], num_gates_on_qubits[edges[i][1]]) - min(
            num_gates_on_qubits[edges[i][0]], num_gates_on_qubits[edges[i][1]]))
    
    # 概率一：优先选择“平均负载低、成功率高”的边
    probs_dist = generate_softmax_dist(-1 * np.divide(np.array(average_gates_for_edges), np.array(edge_success_rates) + 1e-8), temp)

    # 概率二：优先选择“两端更均衡”的边
    probs_dist_2 = generate_softmax_dist(-1 * np.array(extra_gates_for_edges), temp)
    
    # 综合两种偏好
    probs_dist = np.multiply(probs_dist, probs_dist_2)
    probs_dist /= np.sum(probs_dist)
    
    # 记录哪些边已尝试
    tried_placements = np.array([False for i in range(num_edges)])
    
    for i in range(num_edges):
        # 成功率太低的边直接禁用
        if edge_success_rates[i] < 1e-1:
            probs_dist[i] = 0
            tried_placements[i] = True
            
        # 若边上两端 qubit 还几乎没负载，则也先不选
        if average_gates_for_edges[i] < 1:
            probs_dist[i] = 0
            
    # 若没有可选边，则返回 None
    if np.abs(np.sum(probs_dist)) < 1e-10:
        return None
    
    # 重新归一化
    probs_dist /= np.sum(probs_dist)
    
    # 记录每个 qubit 最近放置的门
    last_gates_on_qubits = [None for i in range(num_qubits)]
    
    for i in range(len(gate_params)):
        for j in range(len(gate_params[i])):
            last_gates_on_qubits[gate_params[i][j]] = circ_gates[i]
    
    chosen_placement = None
    
    # 不断尝试采样边，直到找到合法边或全部失败
    while (True):
        placement = np.random.choice(num_edges, p=probs_dist)
        
        # 若边两端最近门不是当前新门，则接受
        # 注意：这里原代码两次都检查了 edges[placement][0]，没有检查 [1]
        # 这里只是注释说明，不改动原代码
        if (new_gate != last_gates_on_qubits[edges[placement][0]]) and (new_gate != last_gates_on_qubits[edges[placement][0]]):
            chosen_placement = placement
            break
        
        # 否则标记为已尝试
        tried_placements[placement] = True
        
        # 若反向边存在，也一并标记
        if edges[placement][::-1] in edges:
            tried_placements[edges.index(edges[placement][::-1])] = True

        # 若所有边都尝试过，则退出
        if np.all(tried_placements):
            break
            
        # 当前边概率清零
        probs_dist[placement] = 0
        
        # 若反向边存在，也一并清零
        if edges[placement][::-1] in edges:
            probs_dist[edges.index(edges[placement][::-1])] = 0

        # 若总概率几乎为 0，则无合法边可选
        if np.abs(np.sum(probs_dist)) < 1e-6:
            return None
        
        # 重新归一化
        probs_dist /= np.sum(probs_dist)
        

    # 若找到合法边，则返回该边；否则返回 None
    if chosen_placement is not None:
        return edges[chosen_placement]    
    else:
        return None
    
    
    
def generate_device_aware_gate_circ(device_name,props_dict, conf_dict, basis_gates, coupling_map,num_device_qubits, date,num_qubits, num_embed_gates,
                                    num_var_params=0, ent_prob=0.5,
                                    add_rotation_gates=False, param_focus=2,
                                    num_meas_qubits=1, num_trial_mappings=100,
                                    temp=1e-2,
                                    connectivity=None, t1_times=None,
                                    t2_times=None, meas_succ_probs=None,
                                    gates_param_nums=None,
                                    gate_times=None, ent_succ_probs=None, 
                                    braket_device_properties=None,
                                    braket_device_name=None,
                                    symmetric_connectivity=False):
    """
    Generate a device-aware circuit via biased random sampling,
    along with a qubit mapping from logical to physical
    qubits based on device connectivity and calibration data.
    """
    
    # 先从 IBM 设备属性中提取所需的设备信息
    (
        num_device_qubits, connectivity, t1_times, t2_times,
        meas_succ_probs,basis_gates, gates_param_nums, gate_times,
        ent_succ_probs, one_qubit_succ_probs, qubit_inds
    ) = extract_properties_from_ibm_device(
      device_name, props_dict, basis_gates, coupling_map, num_device_qubits
    )
    
    # get a good qubit mapping
    # 先生成若干候选物理映射，并从中挑一个质量较好的
    
    potential_mappings, mapping_edges = generate_qubit_mappings(connectivity, num_device_qubits, num_qubits,
                                                                qubit_inds, num_trial_mappings)

    # 计算每个物理 qubit 的平均相干时间，这里取 (T1 + T2)/2
    coherence_times = {qubit: np.mean([t1_times[qubit], t2_times[qubit]]) for qubit in qubit_inds}

    # 评估每个候选映射的质量
    mappings_quality = compute_mappings_quality(potential_mappings, mapping_edges, t1_times, t2_times,
                                                meas_succ_probs, ent_succ_probs, gate_times, num_meas_qubits,
                                                coherence_times, basis_gates[1])

    # 将映射质量转成 softmax 概率，再按概率随机选一个映射
    mapping_probs = generate_softmax_dist(mappings_quality, temp)
    best_ind = np.random.choice(len(mapping_probs), p=mapping_probs)
    selected_mapping, selected_mapping_edges = potential_mappings[best_ind], mapping_edges[best_ind]

    # selected_mapping 转为 numpy 数组，便于查找下标
    sel_map = np.array(selected_mapping)

    # 将选中的物理边转换为逻辑边（逻辑 qubit 下标）
    sel_edges = [[np.argwhere(sel_map == e[i]).flatten().item() for i in range(2)] for e in selected_mapping_edges]
    
    # select gates based on coherence times for each qubit, current time spent running gates on each qubit, 2q error rates on each qubit pair

    # 若要求补充旋转门，则将 ry/rz/rx 加入单比特门候选集合
    if add_rotation_gates:
        for rot_gate in ['ry', 'rz', 'rx']:
            if rot_gate not in basis_gates[0]:
                basis_gates[0].append(rot_gate)
                gates_param_nums[0].append(1)

    # 当前所选映射下，每个逻辑 qubit 对应的物理相干时间
    qubit_coherence_times = np.array([coherence_times[qubit] for qubit in selected_mapping])

    # 当前所选映射下，每条边的相干时间（取两端较小值）
    edge_coherence_times = np.array([min(coherence_times[e[0]], coherence_times[e[1]]) for e in selected_mapping_edges])

    # 边数
    num_edges = len(sel_edges)
    
    # 存储生成出的门序列
    circ_gates = []
    # 存储每个门作用在哪些逻辑 qubit 上
    gate_params = []
    # 输入参数边界
    inputs_bounds = [0]
    # 可训练参数边界
    weights_bounds = [0]
    
    # 当前电路已有参数总数
    num_params_in_circ = 0
    # 当前门索引
    index = 0
    # 目标总参数数 = embedding 参数数 + variational 参数数
    max_params = num_embed_gates + num_var_params

    # 记录每个逻辑 qubit 上当前已有多少门
    num_gates_on_qubits = np.zeros(num_qubits)
    
    # 根据参数门个数构造采样概率：
    # 参数越多的门在 param_focus 大时越容易被采样
    gate_sample_probs = [generate_softmax_dist(param_focus * np.array(gates_param_nums[0]), 1),
                         generate_softmax_dist(param_focus * np.array(gates_param_nums[1]), 1)]

    # 采样单比特门/双比特门的概率
    gate_qubit_probs = [1 - ent_prob, ent_prob]
    
    # 记录哪些门是参数门
    param_indices = []
    
    # 直到参数数达到目标为止
    while (num_params_in_circ < max_params):
        success = False
        
        # 每轮局部拷贝一份当前概率，避免永久修改原始概率分布
        curr_sample_probs = [np.copy(gate_sample_probs[i]) for i in range(2)]
        curr_qubit_probs = [gate_qubit_probs[i] for i in range(2)]
        
        while success == False:
            # 第一层强制选单比特门，避免一开始就放双比特门
            if num_params_in_circ > 0:
                gate_num_qubits = np.random.choice(2, p=curr_qubit_probs)
            else:
                gate_num_qubits = 0

            # 在对应的 1q/2q 门候选里采样一个具体门
            gate_index = np.random.choice(len(basis_gates[gate_num_qubits]), p=curr_sample_probs[gate_num_qubits])
            new_gate = basis_gates[gate_num_qubits][gate_index]
            
            # 若是单比特门，选择一个逻辑 qubit 放置
            if gate_num_qubits == 0:
                gate_placement = find_qubit_placement(circ_gates, gate_params, new_gate, num_gates_on_qubits, qubit_coherence_times, temp)
            else:
                # 若是双比特门，先取选中映射中每条物理边上的该门成功率
                edge_success_rates = np.array([ent_succ_probs[e[0]][new_gate][e[1]] for e in selected_mapping_edges])
                
                # 再选择一条逻辑边放置
                gate_placement = find_edge_placement(circ_gates, gate_params, new_gate, sel_edges, num_gates_on_qubits,
                                                     edge_success_rates, temp)

            # 若找到了合法位置
            if gate_placement is not None:
                success = True
                
                if gate_num_qubits == 0:
                    # 单比特门只更新对应 qubit 的负载
                    num_gates_on_qubits[gate_placement] += 1
                    
                    # 记录该门作用的逻辑 qubit
                    gate_params.append([gate_placement])
                else:
                    # 双比特门将边两端 qubit 的层数对齐后再 +1
                    max_gates_among_pair = max(num_gates_on_qubits[gate_placement[0]], num_gates_on_qubits[gate_placement[1]])
                    num_gates_on_qubits[gate_placement[0]] = max_gates_among_pair + 1
                    num_gates_on_qubits[gate_placement[0]] = max_gates_among_pair + 1
                    
                    # 记录该门作用的逻辑边
                    gate_params.append(gate_placement)

                # 当前门的参数个数
                new_params = gates_param_nums[gate_num_qubits][gate_index]
                # 更新电路参数总数
                num_params_in_circ += new_params
                    
                # 若该门是参数门，则记录其门索引
                if new_params:
                    param_indices.append(index)
                    
                # 将新门加入电路
                circ_gates.append(new_gate)
                index += 1
            else:
                # 若当前门无法合法放置，则本轮将该门的采样概率置零
                curr_sample_probs[gate_num_qubits][gate_index] = 0
                
                # 若该类门全都不可放置，则切换到另一类门
                if (np.sum(curr_sample_probs[gate_num_qubits]) == 0):
                    curr_qubit_probs[gate_num_qubits] = 0
                    curr_qubit_probs[1 - gate_num_qubits] = 1
                else:
                    # 否则重新归一化该类门的分布
                    curr_sample_probs[gate_num_qubits] = [prob / np.sum(curr_sample_probs[gate_num_qubits]) for prob in curr_sample_probs[gate_num_qubits]]

    # randomly choose embed indices
    # 从参数门中随机挑出 num_embed_gates 个门作为 embedding 门
        
    embeds_indices = np.random.choice(param_indices, num_embed_gates, False)
    
    # 根据是否为 embedding 门，构造 inputs_bounds / weights_bounds
    for i, circ_gate in enumerate(circ_gates):
        # 当前门作用的 qubit 数，用于区分单比特/双比特门
        num_qubits_for_gate = len(gate_params[i])

        # 当前门参数个数
        num_params_in_gate = gates_param_nums[
            num_qubits_for_gate - 1
        ][basis_gates[num_qubits_for_gate - 1].index(circ_gate)]

        # 若不是参数门，则边界保持不变
        if i not in param_indices:
            inputs_bounds.append(inputs_bounds[-1])
            weights_bounds.append(weights_bounds[-1])
        else:
            # 若是 embedding 门，则计入 inputs_bounds
            if i in embeds_indices:
                inputs_bounds.append(
                    inputs_bounds[-1] + num_params_in_gate
                )
                weights_bounds.append(weights_bounds[-1])
            else:
                # 否则计入 variational weights
                inputs_bounds.append(inputs_bounds[-1])
                weights_bounds.append(weights_bounds[-1] + num_params_in_gate)
                    
    # choose the best qubits to measure
    # 根据测量成功率选择最终测量的逻辑 qubit
    
    curr_meas_probs = generate_softmax_dist([meas_succ_probs[qubit] for qubit in sel_map], temp)
    meas_qubits = np.random.choice(num_qubits, num_meas_qubits, False, p=curr_meas_probs)
        
    # 返回：
    #   circ_gates: 门序列
    #   gate_params: 每个门作用的逻辑位置
    #   inputs_bounds: 输入参数边界
    #   weights_bounds: 可训练参数边界
    #   selected_mapping: 逻辑 qubit 到物理 qubit 的映射
    #   meas_qubits: 被选中测量的逻辑 qubit
    return circ_gates, gate_params, inputs_bounds, weights_bounds, selected_mapping, meas_qubits