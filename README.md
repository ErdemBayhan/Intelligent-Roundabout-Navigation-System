# Real-Time Traffic Analysis and Decision System

This project is a comprehensive driving assistance system that utilizes computer vision to analyze real-time video feeds from a vehicle's perspective. It performs lane detection, traffic sign/light recognition, and vehicle detection to make informed driving decisions based on a hierarchical state machine.

## Key Features

- **Lane Segmentation:** Uses a pre-trained YOLOPv2 model to detect lane lines.
- **Traffic Sign & Light Recognition:** Employs a custom-trained YOLOv8 model to identify various traffic signs and lights.
- **Hierarchical State Machine:** Dynamically determines the vehicle's current driving state (e.g., Normal Road, Intersection Entry, Inside Intersection).
- **Advanced Decision Logic:** A rule-based engine makes real-time driving decisions (STOP, WAIT, GO) based on the current state, traffic signals, and presence of priority vehicles.
- **Priority Vehicle Detection:** Monitors a specific Region of Interest (ROI) at intersection entries to detect vehicles that have the right of way.
- **Interactive Status Panel:** A user-friendly interface that displays all critical information, including road type, traffic light status, and the final driving decision.
- **Video Output:** Saves the processed video with all visualizations and the status panel to an output file.

## File Structure

```
.
├── data
│   └── weights
│       ├── best.pt         # YOLOv8 sign model
│       └── yolopv2.pt      # YOLOPv2 lane model
├── output                  # Folder for saved video outputs
├── utils
│   └── utils.py          # Helper functions and classes
├── combined.py             # Main script for traffic analysis
├── Interactive BEV Point Selector.py # Tool for ROI calibration
├── requirements.txt        # Project dependencies
└── test_video.mp4          # Sample video for testing
```

## Setup and Installation

### For PyCharm Users (Recommended)

1.  Open the project folder directly in PyCharm.
2.  PyCharm should automatically detect it's a Python project. Go to **File > Settings > Project: [YourProjectName] > Python Interpreter**.
3.  Click the gear icon and select **"Add..."**. Choose **"Virtualenv Environment"**, make sure a new environment is selected, and click **OK**. This will create an isolated environment for the project.
4.  Once the environment is created, open the **Terminal** window at the bottom of PyCharm.
5.  Run the following command in the terminal to install all necessary libraries:
    ```bash
    pip install -r requirements.txt
    ```

### For General Command-Line Users

1.  Navigate to the project's root directory in your terminal.
2.  Create a virtual environment:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows use `venv\Scripts\activate`
    ```
3.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: For GPU acceleration, it's recommended to install PyTorch separately from its official website with the correct CUDA version before running the command above.*

## Usage

### Main Analysis Script

To run the main analysis script, use the following command structure in the terminal. All arguments are shown with their default values from the project.

```bash
python combined.py --lane-weights "data/weights/yolopv2.pt" --sign-weights "data/weights/best.pt" --source "test_video.mp4"--device 0
```

-   `--lane-weights`: Path to the YOLOPv2 lane segmentation model.
-   `--sign-weights`: Path to the YOLOv8 traffic sign model.
-   `--source`: Path to the input video.
-   `--output`: Path to save the processed output video.
-   `--device`: The device to run inference on. Use `0` for the first CUDA-enabled GPU, or `cpu` to use the CPU.

### ROI Calibration Tool

The main script uses two Regions of Interest (ROI) defined by coordinates. To get the correct coordinates for a new video, use the interactive point selector tool:
```bash
python "Interactive BEV Point Selector.py" --source test_video.mp4
```
-   Pause the video on a suitable frame, select 4 points, and press 'S'. The tool will print the coordinate array to the console. Copy this array and paste it into the `src_pts` or `priority_roi_pts` variable in `combined.py`.