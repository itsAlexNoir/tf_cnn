#!/usr/bin/env bash

for (( counter=0; counter<200; counter++ ))
do
echo "Launching experiment number: $counter"
python ../training/train_cifar_for_scheduling.py --input_file ../training/configs/resnet_v2.yml --dataset_path /mnt/rnd_ai_datasets2/daily_work/data/POCs/202002_death_neuron_loss/datasets/cifar10 --output_folder $counter
echo "Finished $counter"
done
printf "\n"
