#!/bin/bash

# python circuit_inference.py \
#   --dataset vowel_4 \
#   --num_circs 25 \
#   --num_runs_per_circ 5 \
#   --encoding_type angle \
#   --device_name ibm_fez \
#   --circs_dir ./experiments/vowel_4/40_params/ibm_fez/elivagar/search_100_ibm_fez \
#   --num_test_samples 120 \
#   --results_save_dir noise_sim \
#   --transpiler_opt_level 1 \
#   --circ_prefix trial \
#   --use_qubit_mapping \
#   --qubit_mapping_filename qubit_mapping.txt \
#   --device_properties_file ./device_properties/ibm/ibm_fez/ibm_fez_2025-11-03.json \
#   --device_properties_format json

  python circuit_inference.py \
  --dataset vowel_4 \
  --num_circs 25 \
  --num_runs_per_circ 5 \
  --encoding_type angle \
  --device_name ibm_fez \
  --circs_dir ./experiments/vowel_4/40_params/ibm_fez/elivagar/search_100_ibm_fez \
  --num_test_samples 120 \
  --results_save_dir noise_sim_2025-11-02 \
  --transpiler_opt_level 1 \
  --circ_prefix trial \
  --use_qubit_mapping \
  --qubit_mapping_filename qubit_mapping.txt \
  --device_properties_file ./device_properties/ibm/ibm_fez/ibm_fez_2025-11-02.json \
  --device_properties_format json \
  --file_suffix _2025-11-02 \
  > circuit_inference_2025-11-02.log 2>&1