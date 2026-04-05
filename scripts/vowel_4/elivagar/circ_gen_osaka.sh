#!/bin/bash

# python generate_device_aware_circuits.py --target_dataset vowel_4 --num_circs 2500 --device_name ibm_osaka --save_dir ./experiments/vowel_4/40_params/ibm_osaka/elivagar --temp 0.5 --add_rotations
python generate_device_aware_circuits.py --target_dataset vowel_4 --num_circs 2500 --device_name ibm_fez --save_dir ./experiments/vowel_4/40_params/ibm_fez/elivagar --ibm_device_properties_path ./device_properties/ibm --date 2025-11-01 --temp 0.5 --add_rotations