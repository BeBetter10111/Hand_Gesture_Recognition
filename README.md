# Hand Gesture Recognition

A CPU-only project for recognizing isolated American Sign Language (ASL) signs from webcam video. It uses YOLO and MediaPipe to extract features and a PyTorch classifier to display the three most likely signs.

The live demo uses the [50-sign vocabulary](configs/signs_50.txt). The [100-sign vocabulary](configs/signs_100.txt) is used for training and offline evaluation.

## Requirements

- Windows with PowerShell and Docker Desktop running Linux containers.
- A webcam and a browser with camera access, such as Chrome or Edge.
- The local Docker image `hand-gesture-session7:cpu`.
- The classifier and its JSON metadata in `models/session7/`, plus `models/hand_yolov8n.onnx` and `models/mobilenet_v3_small-047dcff4.onnx`.

Model files and datasets are stored locally and excluded from Git.

## Run the webcam demo

1. Start Docker Desktop.
2. From the project folder, run this command in PowerShell.

   ```powershell
   .\scripts\live_demo_docker.ps1
   ```

3. When the server is ready, open the [webcam demo](http://127.0.0.1:8765/). Click **Start camera** and allow camera access.
4. Keep your face, shoulders, and hands in view. Sign one word and pause to see the top three predictions.

The demo adds the top prediction to **Sentence** after each sign. Choose another prediction to replace the last word, edit the text directly, or click **Finish sentence** to add a period.

Use **Show hand landmarks** to see the numbered joints. **Test an image** checks landmarks on a saved photo, such as the local samples in `data/interim/asl_hand_samples/`.

Click **Stop camera** to release the webcam. Press `Ctrl+C` in PowerShell to stop the server.

## Training

Training and export use Python 3.12. The [requirements folder](requirements/) contains the CPU dependency lists for PyTorch and TensorFlow. Training, evaluation, and export commands are in [scripts/](scripts/).
