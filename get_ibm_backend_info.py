import json
import os
from collections import Counter
def get_ibm_backend_info_json(ibm_device_properties_path, device_name, date):
    # 构造 JSON 文件路径
    filename = os.path.join(
        ibm_device_properties_path,
        device_name,
        f'{device_name}_{date}.json'
    )

    # 读取 JSON 文件
    with open(filename, 'r', encoding='utf-8') as f:
        props_dict, conf_dict = json.load(f)

    # 从 config 中提取信息
    basis_gates = conf_dict.get('basis_gates', [])
    coupling_map = conf_dict.get('coupling_map', [])
    num_device_qubits = len(props_dict.get('qubits', []))  

    return props_dict, conf_dict,basis_gates, coupling_map,num_device_qubits