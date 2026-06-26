#!/usr/bin/env bash
# Fix NumPy 2.x breaking ROS cv_bridge and system matplotlib in Docker.
set -euo pipefail

echo "Current numpy: $(python3 -c 'import numpy; print(numpy.__version__)' 2>/dev/null || echo 'not installed')"

pip install --upgrade "numpy>=1.23.0,<2.0.0"

echo "numpy after fix: $(python3 -c 'import numpy; print(numpy.__version__)')"

python3 -c "from cv_bridge import CvBridge; print('cv_bridge OK')"
python3 -c "from ultralytics import YOLO; print('ultralytics OK')"

echo "Done. Rebuild and run:"
echo "  cd /workspace/modular_approach && colcon build --packages-select modular_perception_pkg"
echo "  source install/setup.bash && ros2 run modular_perception_pkg perception_node"
