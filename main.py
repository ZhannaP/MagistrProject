import threading

from model import EmotionModel
from view import EmotionApp
from controller import EmotionController
from face_detector import FaceDetector
from robot_reaction import RobotReactionManager

USE_FACE_DETECTOR = True

WEIGHTS_PATH = r"C:\Study\Magistr\model_weights\final_FER2013_RAFDB_Combined.keras"

CONFIDENCE_THRESHOLD = 0.4


def main() -> None:
    detector = FaceDetector() if USE_FACE_DETECTOR else None

    model = EmotionModel(
        weights_path=WEIGHTS_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        face_detector=detector,
    )
    view = EmotionApp()
    controller = EmotionController(
        model=model, view=view, reaction=RobotReactionManager()
    )

    threading.Thread(target=controller.load_model, daemon=True).start()
    view.mainloop()


if __name__ == "__main__":
    main()
