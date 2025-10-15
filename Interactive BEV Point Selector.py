import cv2
import numpy as np
import argparse

# --- Global Variables ---
# List to store the selected points
points = []
# To track if a point is being dragged and which one
dragging_point_index = -1


def mouse_handler(event, x, y, flags, param):
    """
    Handles mouse events. Manages clicking, dragging, and dropping operations.
    """
    global points, dragging_point_index

    frame_copy = param['frame'].copy()

    # When the left mouse button is pressed
    if event == cv2.EVENT_LBUTTONDOWN:
        # Check if the click is near an existing point
        for i, p in enumerate(points):
            # If clicked within 15 pixels, start dragging
            if np.linalg.norm(np.array(p) - np.array((x, y))) < 15:
                dragging_point_index = i
                return

        # If there are less than 4 points, add a new one
        if len(points) < 4:
            points.append((x, y))
            dragging_point_index = len(points) - 1

    # When the mouse moves
    elif event == cv2.EVENT_MOUSEMOVE:
        # If a point is being dragged, update its position
        if dragging_point_index != -1:
            points[dragging_point_index] = (x, y)

    # When the left mouse button is released
    elif event == cv2.EVENT_LBUTTONUP:
        # Stop dragging
        dragging_point_index = -1


def main(video_source):
    """Main function, processes the video and manages user interaction."""
    global points

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Error: Could not open video file -> {video_source}")
        return

    # Create the window and bind the mouse event handler
    window_name = 'BEV Point Selector - See Console for Instructions'
    cv2.namedWindow(window_name)

    # Get the first frame
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame from video.")
        return

    cv2.setMouseCallback(window_name, mouse_handler, {'frame': frame})

    paused = False

    print("\n--- Bird's-Eye View (BEV) Point Adjustment Tool ---")
    print(" [P] -> Pause / Play Video")
    print(" [R] -> Reset all points and start over")
    print(" [S] -> Save the 4 selected points and exit")
    print(" [Q] -> Exit without saving")
    print("\n1. Pause the video on a suitable frame by pressing 'P'.")
    print("2. Select 4 corner points with the left mouse button (Recommended order: bottom-left, bottom-right, top-right, top-left).")
    print("3. Fine-tune the points by dragging them.")
    print("4. When you have formed the perfect trapezoid, press 'S'.")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                # If the video ends, rewind or break the loop
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                if not ret: break

        # Send a copy of the frame to the callback in each iteration
        param = {'frame': frame}
        cv2.setMouseCallback(window_name, mouse_handler, param)

        frame_display = frame.copy()

        # Print instructions on the screen
        cv2.putText(frame_display, "'P':Play/Pause, 'R':Reset, 'S':Save, 'Q':Quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Draw the selected points and lines
        if points:
            for i, p in enumerate(points):
                # Make the dragged point green, others red
                color = (0, 255, 0) if i == dragging_point_index else (0, 0, 255)
                cv2.circle(frame_display, p, 10, color, -1)

        # If 4 points are selected, connect them to show the trapezoid
        if len(points) == 4:
            cv2.polylines(frame_display, [np.array(points, np.int32)], isClosed=True, color=(0, 255, 255), thickness=2)

        cv2.imshow(window_name, frame_display)

        key = cv2.waitKey(20) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
        elif key == ord('r'):
            points = []  # Clear the list of points
        elif key == ord('s'):
            if len(points) == 4:
                print("\n" + "=" * 50)
                print(">>> Coordinates saved successfully! <<<")
                print("Copy the line below and paste it into your main code:")
                # Print in the easiest format to copy
                print(f"\nsrc_pts = np.float32({points})\n")
                print("=" * 50 + "\n")
                break
            else:
                print("ERROR: Please select 4 points to save.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Interactive BEV point selector.')
    parser.add_argument('--source', type=str, default='test_video.mp4', help='Path to the video file.')
    args = parser.parse_args()

    main(args.source)