import json
import pickle as pkl

import pennylane as qml
import qiskit_aer.noise as noise
import qiskit.circuit.library as gate_lib

from elivagar.circuits.device_aware import extract_properties_from_braket_device


def _unit_to_seconds(value, unit):
    """将时间单位统一换算为秒。"""
    unit = (unit or '').lower()
    scale = {
        's': 1.0,
        'ms': 1e-3,
        'us': 1e-6,
        'ns': 1e-9,
        'ps': 1e-12,
    }.get(unit, 1.0)
    return float(value) * scale


def _extract_qubit_params(props_dict):
    """从 IBM backend properties 字典中提取每个量子比特的 T1/T2/读出误差。"""
    t1 = {}
    t2 = {}
    p01 = {}
    p10 = {}

    for qi, qitems in enumerate(props_dict.get('qubits', [])):
        for item in qitems:
            name = item.get('name')
            value = item.get('value')
            unit = item.get('unit')

            if name == 'T1':
                t1[qi] = _unit_to_seconds(value, unit)
            elif name == 'T2':
                t2[qi] = _unit_to_seconds(value, unit)
            elif name == 'prob_meas0_prep1':
                p01[qi] = float(value)
            elif name == 'prob_meas1_prep0':
                p10[qi] = float(value)
            elif name == 'readout_error':
                p01.setdefault(qi, float(value))
                p10.setdefault(qi, float(value))

    return t1, t2, p01, p10


def _classify_ibm_basis_gates(props_dict, conf_dict=None):
    """从 IBM 属性和配置里抽取单比特/双比特基础门。"""
    conf_dict = conf_dict or {}
    basis_gates = [[], []]
    seen_1q = set()
    seen_2q = set()

    for gate_info in props_dict.get('gates', []):
        gate_name = gate_info.get('gate', '').lower()
        qubits = gate_info.get('qubits', [])

        if gate_name in ('id', 'reset'):
            continue

        if len(qubits) == 1 and gate_name not in seen_1q:
            basis_gates[0].append(gate_name)
            seen_1q.add(gate_name)
        elif len(qubits) == 2 and gate_name not in seen_2q:
            basis_gates[1].append(gate_name)
            seen_2q.add(gate_name)

    for gate_name in conf_dict.get('basis_gates', []):
        gate_name = gate_name.lower()
        if gate_name in ('id', 'reset'):
            continue

        if gate_name in ('cx', 'cz', 'ecr', 'rzz'):
            if gate_name not in seen_2q:
                basis_gates[1].append(gate_name)
                seen_2q.add(gate_name)
        else:
            if gate_name not in seen_1q:
                basis_gates[0].append(gate_name)
                seen_1q.add(gate_name)

    return basis_gates


def _build_coupling_map_from_conf(conf_dict, num_qubits, symmetric=False):
    """从 IBM configuration 中抽取 coupling_map。"""
    coupling_map = []
    seen = set()

    for edge in conf_dict.get('coupling_map', []):
        if len(edge) != 2:
            continue

        q0, q1 = int(edge[0]), int(edge[1])
        if q0 >= num_qubits or q1 >= num_qubits:
            continue

        if (q0, q1) not in seen:
            coupling_map.append([q0, q1])
            seen.add((q0, q1))

        if symmetric and (q1, q0) not in seen:
            coupling_map.append([q1, q0])
            seen.add((q1, q0))

    return coupling_map


def load_ibm_backend_info_from_json(device_properties_path):
    """从本地 JSON 文件加载 IBM backend 的 properties/configuration。"""
    with open(device_properties_path, 'r', encoding='utf-8') as f:
        payload = json.load(f)

    if isinstance(payload, (list, tuple)) and len(payload) == 2:
        props_dict, conf_dict = payload
    elif isinstance(payload, dict):
        props_dict = payload.get('props_dict') or payload.get('properties') or payload.get('backend_properties')
        conf_dict = payload.get('conf_dict') or payload.get('configuration') or payload.get('backend_configuration')
    else:
        raise ValueError('Unsupported IBM device json format.')

    if props_dict is None or conf_dict is None:
        raise ValueError('JSON file must contain both props_dict and conf_dict.')

    basis_gates = _classify_ibm_basis_gates(props_dict, conf_dict)
    coupling_map = _build_coupling_map_from_conf(conf_dict, len(props_dict.get('qubits', [])))
    return props_dict, conf_dict, basis_gates[0] + basis_gates[1], coupling_map


def build_full_noise_model_from_props_dict(props_dict):
    """仿照 test.py 的方式手工构建 IBM noise model。"""
    nm_local = noise.NoiseModel()
    t1, t2, p01, p10 = _extract_qubit_params(props_dict)
    num_q = len(props_dict.get('qubits', []))

    for q in range(num_q):
        a = float(max(0.0, min(1.0, p01.get(q, 0.0))))
        b = float(max(0.0, min(1.0, p10.get(q, 0.0))))
        nm_local.add_readout_error(noise.ReadoutError([[1 - a, a], [b, 1 - b]]), [q])

    for gate_info in props_dict.get('gates', []):
        gate_name = gate_info.get('gate')
        qubits = gate_info.get('qubits', [])
        n = len(qubits)
        if gate_name is None or n == 0:
            continue

        params = {p.get('name'): p for p in gate_info.get('parameters', [])}
        p_gate = float(params.get('gate_error', {}).get('value', 0.0))
        p_gate = max(0.0, min(1.0, p_gate))
        dep = noise.depolarizing_error(p_gate, n) if p_gate > 0 else None

        tau = 0.0
        if 'gate_length' in params:
            tau = _unit_to_seconds(params['gate_length'].get('value', 0.0), params['gate_length'].get('unit'))

        tr = None
        if tau > 0:
            tr_list = []
            for q in qubits:
                tq1 = t1.get(q)
                tq2 = t2.get(q)
                if tq1 is None or tq2 is None or tq1 <= 0 or tq2 <= 0:
                    tr_list = []
                    break
                tq2 = min(tq2, 2.0 * tq1)
                tr1 = noise.thermal_relaxation_error(tq1, tq2, tau, excited_state_population=0.0)
                tr_list.append(tr1)

            if tr_list:
                tr = tr_list[0]
                for err in tr_list[1:]:
                    tr = tr.expand(err)

        qerr = None
        if dep is not None and tr is not None:
            qerr = dep.compose(tr)
        elif dep is not None:
            qerr = dep
        elif tr is not None:
            qerr = tr

        if qerr is not None:
            nm_local.add_quantum_error(qerr, gate_name, qubits)

    return nm_local


def build_ibm_noise_model_from_json(device_properties_path, symmetric=False):
    """从本地 IBM JSON 构建 noise model，不依赖在线 IBMProvider。"""
    props_dict, conf_dict, basis_gates, coupling_map = load_ibm_backend_info_from_json(device_properties_path)
    if symmetric:
        coupling_map = _build_coupling_map_from_conf(conf_dict, len(props_dict.get('qubits', [])), symmetric=True)
    noise_model = build_full_noise_model_from_props_dict(props_dict)
    index_map = {i: i for i in range(len(props_dict.get('qubits', [])))}
    return noise_model, index_map, basis_gates, coupling_map, props_dict, conf_dict


def convert_braket_properties_to_qiskit_noise_model(device_properties_path, symmetric=False, device_properties=None):
    """将 Braket 设备属性转换为 Qiskit noise model。"""
    gate_names_to_qiskit_gate_names = {
        'xy': gate_lib.XXPlusYYGate(1).name,
        'rxy': gate_lib.XXPlusYYGate(1).name,
        'cphaseshift': gate_lib.CPhaseGate(1).name,
        'cnot': 'cx',
    }

    if device_properties is None:
        device_properties = pkl.load(open(device_properties_path, 'rb'))

    one_qubit_succ_probs, two_qubit_gate_succ_probs, readout_probs, basis_gates, connectivity = extract_properties_from_braket_device(device_properties)
    basis_gates = [
        [gate for gate in basis_gates[0] if gate != 'i'],
        [gate for gate in basis_gates[1] if gate != 'iswap']
    ]

    basis_gates_to_qiskit_gate_errors = {
        'rx': ['rx'],
        'rz': ['rz'],
        'v': ['sx'],
        'xy': ['xx_plus_yy'],
        'cphaseshift': ['cp'],
        'ecr': ['ecr', 'cx'],
        'cnot': ['cx']
    }

    noise_model = noise.NoiseModel()
    qubit_indices = list(one_qubit_succ_probs.keys())
    index_map = {qubit: idx for idx, qubit in enumerate(qubit_indices)}
    coupling_map = []

    for qubit in qubit_indices:
        coupling_map += [[index_map[qubit], index_map[adj_qubit]] for adj_qubit in connectivity[qubit]]

    for basis_gate in basis_gates[0] + basis_gates[1]:
        mapped_name = gate_names_to_qiskit_gate_names.get(basis_gate, basis_gate)
        noise_model.add_basis_gates(mapped_name)

    for qubit in qubit_indices:
        for gate in basis_gates[0]:
            gate_list = basis_gates_to_qiskit_gate_errors.get(gate, [gate])
            for errored_gate in gate_list:
                mapped_name = gate_names_to_qiskit_gate_names.get(errored_gate, errored_gate)
                noise_model.add_quantum_error(
                    noise.errors.depolarizing_error(1 - one_qubit_succ_probs[qubit][gate], 1),
                    [mapped_name],
                    [index_map[qubit]]
                )

    for qubit in qubit_indices:
        noise_model.add_readout_error(
            noise.errors.ReadoutError([
                [readout_probs[qubit], 1 - readout_probs[qubit]],
                [1 - readout_probs[qubit], readout_probs[qubit]]
            ]),
            [index_map[qubit]]
        )

    for qubit in qubit_indices:
        for adj_qubit in connectivity[qubit]:
            for gate in basis_gates[1]:
                gate_list = basis_gates_to_qiskit_gate_errors.get(gate, [gate])
                for errored_gate in gate_list:
                    mapped_name = gate_names_to_qiskit_gate_names.get(errored_gate, errored_gate)
                    noise_model.add_quantum_error(
                        noise.errors.depolarizing_error(1 - two_qubit_gate_succ_probs[qubit][gate][adj_qubit], 2),
                        [mapped_name],
                        [index_map[qubit], index_map[adj_qubit]]
                    )

    if 'v' in basis_gates[0]:
        basis_gates[0] += ['sx']
    if 'ecr' in basis_gates[1]:
        basis_gates[1] += ['cx']

    return noise_model, index_map, basis_gates[0] + basis_gates[1], coupling_map


def get_qiskit_noise_model(device_name=None, mode='test', device_properties_file=None, device_properties_format='auto', symmetric=False):
    """
    纯离线统一入口：
    - JSON -> IBM 本地属性文件，按 test.py 手工构建
    - pickle/pkl/braket -> Braket 本地属性文件转换
    不再支持在线 IBMProvider 回退。
    """
    if device_properties_file is None:
        raise ValueError(
            'Offline-only mode requires --device_properties_file. Online IBMProvider fallback has been disabled.'
        )

    fmt = device_properties_format.lower()
    if fmt == 'auto':
        fmt = 'json' if device_properties_file.lower().endswith('.json') else 'pickle'

    if fmt == 'json':
        noise_model, index_map, basis_gates, coupling_map, _, _ = build_ibm_noise_model_from_json(
            device_properties_file, symmetric=symmetric
        )
        return noise_model, index_map, basis_gates, coupling_map

    if fmt in ('pickle', 'pkl', 'braket'):
        return convert_braket_properties_to_qiskit_noise_model(device_properties_file, symmetric=symmetric)

    raise ValueError(f'Unsupported device_properties_format: {device_properties_format}')


def noisy_dev_from_backend(backend_name, num_qubits):
    raise RuntimeError('Offline-only mode: noisy_dev_from_backend is disabled because it requires online backend access.')


def get_real_backend_dev(backend_name, num_qubits):
    raise RuntimeError('Offline-only mode: get_real_backend_dev is disabled because it requires online backend access.')


get_noise_model = get_qiskit_noise_model
