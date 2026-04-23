#!/bin/bash
# Pull training outputs back to your Mac.
# Usage: bash cluster/05_pull_results.sh <wpi_username>

set -e
USERNAME="${1:-swmoukheiber}"
HOST="turing.wpi.edu"
REMOTE_DIR="/home/$USERNAME/Project4"
LOCAL_DIR="/Users/sulkiami/Desktop/Robotics_ML/Project4"

rsync -avh --progress \
    "$USERNAME@$HOST:$REMOTE_DIR/training_runs/" "$LOCAL_DIR/training_runs/"

rsync -avh --progress \
    "$USERNAME@$HOST:$REMOTE_DIR/logs/" "$LOCAL_DIR/logs/"

echo
echo "Pulled training_runs/ and logs/. Open TensorBoard with:"
echo "  tensorboard --logdir $LOCAL_DIR/training_runs"
