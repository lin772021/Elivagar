import argparse

from elivagar.metric_computation.compute_clifford_nr import compute_clifford_nr_for_circuits
from elivagar.utils.dataset_circuit_hyperparams import dataset_circuit_hyperparams
from elivagar.utils.create_noise_models import get_qiskit_noise_model


def main():
    parser = argparse.ArgumentParser(description='Offline-only Clifford NR driver')
    parser.add_argument('--dataset', required=True, help='which dataset the circuits will be used with')
    parser.add_argument('--num_qubits', default=None, type=int, help='number of qubits used by the generated circuits')
    parser.add_argument('--num_circs', default=2500, type=int, help='number of circuits to process')
    parser.add_argument('--circ_index_offset', default=0, type=int, help='circuit index offset')
    parser.add_argument('--num_cdcs', default=32, type=int, help='number of clifford replicas to use')
    parser.add_argument('--encoding_type', default=None, help='the encoding type to use for the data')
    parser.add_argument('--num_data_reps', default=None, type=int, help='the number of times to re-encode the data')
    parser.add_argument('--device_name', default='offline_device', help='logical device name used for output folders')
    parser.add_argument('--num_shots', default=1024, type=int, help='number of shots')
    parser.add_argument('--circs_dir', required=True, help='the folder where all circuits are stored')
    parser.add_argument('--num_trial_params', default=128, type=int, help='number of parameters to use to compute actual fidelity')
    parser.add_argument('--compute_actual_fidelity', action='store_true', help='whether to compute actual fidelity')
    parser.add_argument('--use_qubit_mapping', action='store_true', help='whether to use qubit mapping')
    parser.add_argument('--save_cnr_scores', action='store_true', help='whether to save aggregated scores')
    parser.add_argument('--device_properties_file', required=True, type=str, help='offline device properties file path')
    parser.add_argument('--device_properties_format', type=str, default='json', choices=['auto', 'json', 'pickle', 'pkl', 'braket'], help='format of device properties file')
    parser.add_argument('--dataset_file_extension', default='txt', type=str, help='extension for the dataset files')
    parser.add_argument('--symmetric', action='store_true', help='whether the device edges are symmetric')
    args = parser.parse_args()

    curr_dataset_hyperparams = dataset_circuit_hyperparams[args.dataset]
    if args.num_qubits is None:
        args.num_qubits = curr_dataset_hyperparams['num_qubits']
    if args.num_data_reps is None:
        args.num_data_reps = curr_dataset_hyperparams['num_data_reps']

    noise_model, index_mapping, basis_gates, coupling_map = get_qiskit_noise_model(
        device_name=args.device_name,
        mode='train',
        device_properties_file=args.device_properties_file,
        device_properties_format=args.device_properties_format,
        symmetric=args.symmetric,
    )

    compute_clifford_nr_for_circuits(
        circ_dir=args.circs_dir,
        num_circs=args.num_circs,
        device_name=args.device_name,
        num_qubits=args.num_qubits,
        num_cdcs=args.num_cdcs,
        num_shots=args.num_shots,
        compute_actual_fidelity=args.compute_actual_fidelity,
        num_trial_params=args.num_trial_params,
        dataset=args.dataset,
        embed_type=args.encoding_type,
        data_reps=args.num_data_reps,
        noise_model=noise_model,
        use_qiskit=True,
        basis_gates=basis_gates,
        coupling_map=coupling_map,
        use_qubit_mapping=args.use_qubit_mapping,
        save=args.save_cnr_scores,
        index_mapping=index_mapping,
        circ_index_offset=args.circ_index_offset,
        dataset_file_extension=args.dataset_file_extension,
        use_real_backend=False,
        device_properties_file=args.device_properties_file,
        device_properties_format=args.device_properties_format,
        symmetric=args.symmetric,
    )


if __name__ == '__main__':
    main()
