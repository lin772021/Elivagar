#!/bin/bash

# python compute_clifford_nr.py --dataset vowel_4 --num_circs 2500 --num_cdcs 32 --device_name ibm_osaka --use_qubit_mapping --save_cnr_scores --encoding_type angle --circs_dir ./experiments/vowel_4/40_params/ibm_osaka/elivagar
python compute_clifford_nr_driver.py \
  --dataset vowel_4 \
  --num_circs 2500 \
  --num_cdcs 32 \
  --device_name ibm_fez \
  --use_qubit_mapping \
  --save_cnr_scores \
  --encoding_type angle \
  --circs_dir ./experiments/vowel_4/40_params/ibm_fez/elivagar \
  --device_properties_file ./device_properties/ibm/ibm_fez/ibm_fez_2025-11-01.json \
  --device_properties_format json