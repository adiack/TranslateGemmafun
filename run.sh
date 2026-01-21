#!/bin/bash

# Activate virtual environment
# Ensure this path matches your local setup
source ~/aiplayground/.venv/bin/activate

# Set environment variables
export CUDA_VISIBLE_DEVICES=0

# Run the application
python demoapp.py
