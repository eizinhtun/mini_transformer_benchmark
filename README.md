# Mini Transformer Benchmark

This project implements a mini Transformer encoder from scratch for a synthetic sequence classification task.

## Task
Given a token sequence, predict whether the first non-padding token appears again in the second half of the non-padding sequence.

## Files
- data.py
- model.py
- train.py
- benchmark.py
- utils.py

## Dataset
CSV files should contain:
- token_01 ... token_20
- mask_01 ... mask_20
- label

## Run
Use the Colab notebook or import `run_benchmark()` from `benchmark.py`.
