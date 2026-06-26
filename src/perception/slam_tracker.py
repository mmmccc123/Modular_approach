import numpy as np

from .transform import orbslam3


class SlamTracker:
    def __init__(self, settings: dict):
        self.mode = settings.get("slam_mode", "stub")
        self.slam = None

        if self.mode == "orbslam3" and orbslam3 is not None:
            vocab = settings.get("orbslam_vocab", "Vocabulary/ORBvoc.txt")
            config = settings.get("orbslam_config", "config.yaml")
            sensor = getattr(orbslam3.Sensor, settings.get("orbslam_sensor", "STEREO"))
            self.slam = orbslam3.system(vocab, config, sensor)
            self.slam.initialize()

    def process(self, left_image, right_image, timestamp=None) -> np.ndarray:
        if self.slam is not None:
            self.slam.process_image_stereo(left_image, right_image, timestamp or 0.0)
            tcw = self.slam.get_current_pose()
            if tcw is not None:
                return np.linalg.inv(np.asarray(tcw))
        return np.eye(4)
