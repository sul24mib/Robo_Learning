#!/bin/bash
# One-time: copy Project4 to Turing.
# Replace USERNAME with your WPI username.

set -e
USERNAME="${1:-swmoukheiber}"
HOST="turing.wpi.edu"
REMOTE_DIR="/home/$USERNAME/Project4"

LOCAL_DIR="/Users/sulkiami/Desktop/Robotics_ML/Project4"

echo "Syncing $LOCAL_DIR  ->  $USERNAME@$HOST:$REMOTE_DIR"
rsync -avh --progress \
    --exclude '.git' \
    --exclude '__pycache__' \
    --exclude '*.pyc' \
    --exclude 'training_runs' \
    --exclude 'MY_NOTES.md' \
    --exclude 'teleop_guide.pdf' \
    --exclude 'teleop_guide.tex' \
    --exclude 'teleop_guide.log' \
    --exclude 'teleop_guide.aux' \
    --exclude 'teleop_guide.out' \
    "$LOCAL_DIR/" "$USERNAME@$HOST:$REMOTE_DIR/"

echo
echo "Done. Next: ssh $USERNAME@$HOST and run cluster/02_setup_env.sh"
