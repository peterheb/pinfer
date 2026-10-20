#!/bin/sh
# Spark-X2.5 through pinfer serve on the CPU, 3 servers x 4 threads
cd /home/phebert/pinfer-models/tmp/think-budget
scripts/vpy scripts/tb_cpu.py spark-x2.5-1.7b --n gsm8k=40,math500=40,arc=40 --budgets 512,1024,2048,4096 --jobs 3 --threads 4 --port 8720 > logs/spark-1.7b.log 2>&1
scripts/vpy scripts/tb_cpu.py spark-x2.5-4b --n gsm8k=30,math500=30,arc=30 --budgets 512,1024,2048,4096 --jobs 3 --threads 4 --port 8730 > logs/spark-4b.log 2>&1
