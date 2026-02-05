#!/bin/bash

# Script to send data to Snake model through named pipe

INPUT_PIPE="/tmp/snake_input_pipe"
OUTPUT_PIPE="/tmp/snake_output_pipe"

if [ $# -eq 0 ]; then
    # Default test data
    echo "Sending default test data..."
    DATA="0.000000 1.000000 0.000000 1.000000 0.000000 0.000000 0.000000 0.000000 1.000000 0.000000 0.000000 1.000000 0.000000 1.000000 0.000000 0.000000 0.000000 1.000000 0.000000 0.000000"
else
    DATA="$@"
fi

echo "Sending data: $DATA"
echo "$DATA" > $INPUT_PIPE &

# Read output
OUTPUT=$(cat $OUTPUT_PIPE)
echo "Received output: $OUTPUT"
