# prjDeepDino

A small Windows-oriented computer-vision project that learns to control the Chrome Dino game from screenshots. It captures labeled gameplay frames, prepares image tensors, trains a convolutional classifier, and uses the predictions to send keyboard actions.

> This is an experimental project, not a general-purpose game-playing agent. Its workflow depends on screen geometry, locally collected training data, and Windows desktop automation.

## Workflow

1. Open `chrome://dino/` in Google Chrome.
2. Review the capture coordinates in `Prepare.py` (`Sample.IMG_Crop_X` and `Sample.IMG_Crop_Y`). The capture rectangle must match the Dino game area on your display.
3. Run `CaptScr.py` and collect examples by pressing **Space** to begin; **Up** and **Down** label frames for the corresponding actions. Unlabeled frames are recorded as the neutral action.
4. Review the timestamped directory created under `Data/` and remove unwanted captures.
5. Run `Prepare.py` to resize and grayscale the images and generate `X.npy` and `Y.npy`.
6. Run `Train.py` to train the CNN and save the best weights to `Dino.h5`.
7. Open the Dino game again and run `Play.py` to capture the screen, predict an action, and send the corresponding keyboard input.

Run scripts from the repository directory so their relative paths resolve.

## Project files

| File | Responsibility |
| --- | --- |
| `CaptScr.py` | Captures screenshots and labels them from keyboard input. |
| `Prepare.py` | Defines image dimensions/model settings and creates the NumPy training arrays. |
| `Train.py` | Builds and trains the TensorFlow/Keras convolutional classifier. |
| `Play.py` | Loads trained weights, captures the game area, predicts an action, and sends keyboard input. |
| `1.py` | Displays prepared samples for visual inspection. |

## Dependencies and platform

The scripts import Python packages including NumPy, TensorFlow, Matplotlib, scikit-image, tqdm, Pillow, keyboard, pywin32, and OpenCV (for the optional sample viewer).

The capture and playback workflow uses Windows-specific desktop automation (`PIL.ImageGrab` and `WScript.Shell` through `win32com`). A compatible Windows environment and Chrome installation are therefore required for the complete workflow. Install dependencies in an isolated environment using package versions compatible with the TensorFlow version you intend to use; this repository does not pin versions.

## Data and outputs

- Captures are written beneath `Data/` in a timestamped folder.
- `Prepare.py` writes `X.npy` and `Y.npy` in the working directory.
- `Train.py` writes the best model weights to `Dino.h5`.

These generated files are local workflow artifacts and are not provided as a reproducible pretrained model.

## Limitations

- Capture coordinates are display-dependent and must be calibrated manually.
- The classifier depends on representative, correctly labeled screenshots.
- Training and playback use fixed settings in the source files rather than a command-line interface.
- There is no automated test suite or dependency lock file.
- The full screen-capture and keyboard-control loop has not been validated across different Windows display configurations.

## License

This project is distributed under the GNU General Public License v3.0. See [LICENSE](LICENSE).
