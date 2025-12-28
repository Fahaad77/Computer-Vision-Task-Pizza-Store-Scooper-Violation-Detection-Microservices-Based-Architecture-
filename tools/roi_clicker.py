import json
import os

import cv2


IMAGE_PATH = os.environ.get("ROI_IMAGE_PATH", "tools/roi_frame.jpg")


def main():
    image = cv2.imread(IMAGE_PATH)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {IMAGE_PATH}")

    points = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append([x, y])
            cv2.circle(image, (x, y), 4, (0, 255, 0), -1)
            if len(points) > 1:
                cv2.line(image, tuple(points[-2]), tuple(points[-1]), (0, 255, 0), 2)
            cv2.imshow("ROI Clicker", image)

    cv2.imshow("ROI Clicker", image)
    cv2.setMouseCallback("ROI Clicker", on_click)

    print("Click ROI points on the image. Press 'p' to print points, 'c' to clear, 'q' to quit.")
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord("p"):
            print(json.dumps(points))
        elif key == ord("c"):
            points.clear()
            image = cv2.imread(IMAGE_PATH)
            if image is not None:
                cv2.imshow("ROI Clicker", image)
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
