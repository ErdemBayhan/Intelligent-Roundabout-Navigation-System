import argparse
import time
from pathlib import Path
import cv2
import torch
import numpy as np
import math

# --- REQUIRED LIBRARIES ---
from ultralytics import YOLO
from utils.utils import time_synchronized, select_device, lane_line_mask, LoadImages


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lane-weights', type=str, default='data/weights/yolopv2.pt',
                        help='Path to the lane segmentation model')
    parser.add_argument('--sign-weights', type=str, default='data/weights/best.pt',
                        help='Path to the YOLOv8 sign recognition model (.pt)')
    parser.add_argument('--source', type=str, default='test_video2.mp4', help='source')
    parser.add_argument('--img-size', type=int, default=640, help='inference size (pixels)')
    parser.add_argument('--device', default='cpu', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--output', type=str, default='output/output_video.mp4', help='output video file path')
    return parser


# --- HELPER FUNCTIONS ---
def check_parallelism(bev_mask, min_area, ratio, threshold):
    try:
        contours, _ = cv2.findContours(bev_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = [c for c in contours if cv2.contourArea(c) > min_area]
        bev_w, bev_h = bev_mask.shape[1], bev_mask.shape[0];
        bev_center_x = bev_w // 2
        left_candidates = [c for c in valid_contours if
                           cv2.moments(c)["m00"] > 0 and (cv2.moments(c)["m10"] / cv2.moments(c)["m00"]) < bev_center_x]
        right_candidates = [c for c in valid_contours if cv2.moments(c)["m00"] > 0 and (
                cv2.moments(c)["m10"] / cv2.moments(c)["m00"]) >= bev_center_x]
        left_lane = max(left_candidates,
                        key=lambda c: cv2.moments(c)["m10"] / cv2.moments(c)["m00"]) if left_candidates else None
        right_lane = min(right_candidates,
                         key=lambda c: cv2.moments(c)["m10"] / cv2.moments(c)["m00"]) if right_candidates else None
        if left_lane is not None and right_lane is not None:
            overall_y_min, overall_y_max = min(left_lane[:, :, 1].min(), right_lane[:, :, 1].min()), max(
                left_lane[:, :, 1].max(), right_lane[:, :, 1].max())
            total_height = overall_y_max - overall_y_min
            if total_height > 50:
                offset = int(total_height * ratio)
                measure_y_top, measure_y_bottom = overall_y_min + offset, overall_y_max - offset
                left_x_top, right_x_top = get_x_at_y_robust(left_lane, measure_y_top), get_x_at_y_robust(right_lane,
                                                                                                         measure_y_top)
                left_x_bottom, right_x_bottom = get_x_at_y_robust(left_lane, measure_y_bottom), get_x_at_y_robust(
                    right_lane, measure_y_bottom)
                if all(v is not None for v in [left_x_top, right_x_top, left_x_bottom, right_x_bottom]):
                    width_top, width_bottom = right_x_top - left_x_top, right_x_bottom - left_x_bottom
                    if width_top > 0 and width_bottom > 0:
                        width_diff = abs(width_top - width_bottom)
                        is_parallel = width_diff < threshold
                        return is_parallel, True
    except Exception:
        pass
    return False, False


def get_x_at_y_robust(contour, y):
    if contour is None or len(contour) < 1: return None
    distances = np.abs(contour[:, 0, 1] - y)
    min_dist_index = np.argmin(distances)
    if distances[min_dist_index] > 20: return None
    return contour[min_dist_index][0][0]


def analyze_lane_orientations(bev_mask, min_area, vertical_angle_tolerance):
    curved_lanes_area = 0
    try:
        contours, _ = cv2.findContours(bev_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = [c for c in contours if cv2.contourArea(c) > min_area]
        for contour in valid_contours:
            if len(contour) < 5: continue
            [vx, vy, x, y] = cv2.fitLine(contour, cv2.DIST_L2, 0, 0.01, 0.01)
            angle = math.degrees(math.atan2(vy, vx));
            if angle < 0: angle += 180
            if abs(angle - 90) > vertical_angle_tolerance:
                curved_lanes_area += cv2.contourArea(contour)
    except Exception:
        pass
    return curved_lanes_area


def detect():
    # --- SETTINGS ---
    opt = make_parser().parse_args()
    device = select_device(opt.device)
    # --- LOAD MODELS ---
    lane_model = torch.jit.load(opt.lane_weights, map_location=device).eval()
    if device.type != 'cpu': lane_model.half()
    sign_model = YOLO(opt.sign_weights)

    # --- PERSPECTIVE AND ROI SETTINGS ---
    src_pts = np.float32([(-1, 666), (1286, 663), (1027, 545), (287, 543)])
    bev_w, bev_h = 400, 600
    dst_pts = np.float32([[0, bev_h], [bev_w, bev_h], [bev_w, 0], [0, 0]])
    perspective_matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    # Priority Vehicle Detection Area (ROI). ADJUST THESE POINTS FOR YOUR VIDEO!
    priority_roi_pts = np.array([[4, 575], [443, 537], [430, 413], [3, 395]], np.int32)

    # --- PARAMETERS AND STATE ---
    current_state = 0
    MIN_LANE_AREA, PARALLEL_WIDTH_DIFF_THRESHOLD, MEASUREMENT_POINT_RATIO = 100, 40, 0.3
    VERTICAL_LANE_TOLERANCE, CURVED_LANE_AREA_THRESHOLD = 15, 500
    EXIT_CONFIRMATION_FRAMES = int(0.6 * 30)
    exit_confirmation_counter = 0

    # --- CLASS NAMES ---
    STOP_SIGN_CLASS, YIELD_SIGN_CLASS = 'regulatory-stop-g8', 'regulatory-yield-g1'
    RED_LIGHT_CLASS, GREEN_LIGHT_CLASS = 'relevant red', 'relevant green'
    PERSON_CLASS, crosswalk_class = 'person', 'cross walk'
    CAR_CLASS = 'car'

    # --- DISPLAY SETTINGS ---
    DISPLAY_VIDEO_W, DISPLAY_VIDEO_H, PANEL_W = 960, 540, 480

    # --- VIDEO PROCESSING LOOP ---
    dataset = LoadImages(opt.source, img_size=opt.img_size, stride=32)

    writer = None

    for path, img, im0s, vid_cap in dataset:
        # Initialize video writer on the first frame
        if writer is None:
            fps = vid_cap.get(cv2.CAP_PROP_FPS)
            frame_width = DISPLAY_VIDEO_W + PANEL_W
            frame_height = DISPLAY_VIDEO_H
            output_path = Path(opt.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))

        # --- MODEL INFERENCE ---
        img_tensor = torch.from_numpy(img).to(device).half() if device.type != 'cpu' else torch.from_numpy(img).to(
            device).float()
        img_tensor /= 255.0
        if img_tensor.ndimension() == 3: img_tensor = img_tensor.unsqueeze(0)
        with torch.no_grad():
            [_, _], seg, ll = lane_model(img_tensor)
        ll_seg_mask = lane_line_mask(ll)
        sign_results = sign_model(im0s, verbose=False, conf=0.70)

        # --- ANALYSIS ---
        detected_labels = set()
        priority_vehicle_detected = False

        if sign_results:
            result = sign_results[0]
            for box in result.boxes:
                label = result.names[int(box.cls)]
                detected_labels.add(label)

                # Check for priority vehicle only in state 2 and inside the ROI
                if current_state == 2 and label == CAR_CLASS:
                    x1, y1, x2, y2 = box.xyxy[0]
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    if cv2.pointPolygonTest(priority_roi_pts, (cx, cy), False) >= 0:
                        priority_vehicle_detected = True

        # --- HIERARCHICAL STATE MACHINE ---
        roundabout_sign_class = 'regulatory-roundabout-g1'
        keep_right_sign_class = 'regulatory-keep-right-g1'
        entry_signs_set = {roundabout_sign_class, YIELD_SIGN_CLASS, keep_right_sign_class}
        rule1 = roundabout_sign_class in detected_labels and YIELD_SIGN_CLASS in detected_labels
        initial_signs_detected = rule1 or (
                    keep_right_sign_class in detected_labels and YIELD_SIGN_CLASS in detected_labels)
        crosswalk_detected = crosswalk_class in detected_labels
        any_entry_sign_visible = not detected_labels.isdisjoint(entry_signs_set)

        bev_mask = cv2.warpPerspective(ll_seg_mask.astype(np.uint8), perspective_matrix, (bev_w, bev_h))
        curved_area = analyze_lane_orientations(bev_mask, MIN_LANE_AREA, VERTICAL_LANE_TOLERANCE)
        are_lanes_parallel_now, can_make_decision = check_parallelism(bev_mask, MIN_LANE_AREA, MEASUREMENT_POINT_RATIO,
                                                                      PARALLEL_WIDTH_DIFF_THRESHOLD)

        if current_state == 0:
            if initial_signs_detected: current_state = 1
        elif current_state == 1:
            if crosswalk_detected or initial_signs_detected or any_entry_sign_visible:
                pass
            else:
                if curved_area > CURVED_LANE_AREA_THRESHOLD: current_state = 2
        elif current_state == 2:
            if curved_area < CURVED_LANE_AREA_THRESHOLD:
                current_state = 3;
                exit_confirmation_counter = 0
        elif current_state == 3:
            if can_make_decision and are_lanes_parallel_now:
                exit_confirmation_counter += 1
            else:
                exit_confirmation_counter = 0
            if exit_confirmation_counter >= EXIT_CONFIRMATION_FRAMES: current_state = 0

        # --- DECISION LOGIC ---
        stop_sign_detected = STOP_SIGN_CLASS in detected_labels
        yield_sign_detected = YIELD_SIGN_CLASS in detected_labels
        red_light_detected = RED_LIGHT_CLASS in detected_labels
        green_light_detected = GREEN_LIGHT_CLASS in detected_labels
        person_detected = PERSON_CLASS in detected_labels
        is_pedestrian_scenario = person_detected and crosswalk_detected

        # Priority 1: Pedestrian scenario overrides all other rules
        if is_pedestrian_scenario:
            decision = "STOP"
        else:
            # Priority 2: Decide based on the current road state
            if current_state == 2:  # Intersection Entry (Curve detected)
                if red_light_detected:
                    decision = "STOP"
                elif green_light_detected:
                    decision = "WAIT" if priority_vehicle_detected else "GO"
                else:  # No lights, check signs
                    if stop_sign_detected:
                        decision = "STOP"
                    elif yield_sign_detected:
                        decision = "WAIT" if priority_vehicle_detected else "GO"
                    else:
                        decision = "WAIT" if priority_vehicle_detected else "GO"
            elif current_state == 1:  # Intersection Approach
                if red_light_detected or stop_sign_detected:
                    decision = "STOP"
                else:
                    decision = "GO"
            elif current_state == 3:  # Inside Intersection
                decision = "GO"
            else:  # Normal Road (current_state == 0)
                if red_light_detected:
                    decision = "STOP"
                else:
                    decision = "GO"

        # --- VISUALIZATION ---
        display_frame = sign_results[0].plot()
        cv2.polylines(display_frame, [np.int32(src_pts)], isClosed=True, color=(0, 255, 0), thickness=2)
        cv2.polylines(display_frame, [priority_roi_pts], isClosed=True, color=(255, 255, 0), thickness=2)
        display_frame_resized = cv2.resize(display_frame, (DISPLAY_VIDEO_W, DISPLAY_VIDEO_H))

        # --- STATUS PANEL ---
        combined_display = np.zeros((DISPLAY_VIDEO_H, DISPLAY_VIDEO_W + PANEL_W, 3), dtype=np.uint8)
        combined_display[0:DISPLAY_VIDEO_H, 0:DISPLAY_VIDEO_W] = display_frame_resized

        panel_x_start, value_x_offset, y_pos = DISPLAY_VIDEO_W + 20, DISPLAY_VIDEO_W + 250, 40
        cv2.putText(combined_display, "STATUS PANEL", (panel_x_start, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 0), 2);
        y_pos += 50

        font_scale_info, y_increment = 0.7, 40

        current_light_text = "None";
        if red_light_detected:
            current_light_text = "Red"
        elif green_light_detected:
            current_light_text = "Green"
        light_color = (0, 0, 255) if current_light_text == "Red" else (0, 255,
                                                                       0) if current_light_text == "Green" else (255,
                                                                                                                 255,
                                                                                                                 255)
        cv2.putText(combined_display, "Traffic Light:", (panel_x_start, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale_info, (255, 255, 255), 1)
        cv2.putText(combined_display, current_light_text, (value_x_offset, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale_info, light_color, 2);
        y_pos += y_increment

        road_type_text = "Normal Road"
        if current_state in [1, 2]:
            road_type_text = "Intersection Entry"
        elif current_state == 3:
            road_type_text = "Inside Intersection"
        cv2.putText(combined_display, "Road Type:", (panel_x_start, y_pos), cv2.FONT_HERSHEY_SIMPLEX, font_scale_info,
                    (255, 255, 255), 1)
        cv2.putText(combined_display, road_type_text, (value_x_offset, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale_info, (255, 255, 255), 2);
        y_pos += y_increment

        is_in_roundabout = "Yes" if current_state == 3 else "No"
        cv2.putText(combined_display, "In Intersection?:", (panel_x_start, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale_info, (255, 255, 255), 1)
        cv2.putText(combined_display, is_in_roundabout, (value_x_offset, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale_info, (255, 255, 255), 2);
        y_pos += y_increment

        if current_state == 2:
            priority_car_text = "Detected" if priority_vehicle_detected else "None"
            priority_car_color = (0, 165, 255) if priority_vehicle_detected else (255, 255, 255)
            cv2.putText(combined_display, "Priority Vehicle:", (panel_x_start, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale_info, (255, 255, 255), 1)
            cv2.putText(combined_display, priority_car_text, (value_x_offset, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale_info, priority_car_color, 2);
            y_pos += y_increment

        pedestrian_status = "Detected" if is_pedestrian_scenario else "None"
        pedestrian_color = (0, 0, 255) if is_pedestrian_scenario else (255, 255, 255)
        cv2.putText(combined_display, "Pedestrian Status:", (panel_x_start, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale_info, (255, 255, 255), 1)
        cv2.putText(combined_display, pedestrian_status, (value_x_offset, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale_info, pedestrian_color, 2);
        y_pos += 60

        decision_color = (0, 0, 255) if decision == "STOP" else (0, 255, 255) if decision == "WAIT" else (0, 255, 0)
        cv2.putText(combined_display, "DECISION:", (panel_x_start, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2);
        y_pos += 55
        cv2.putText(combined_display, decision, (panel_x_start + 40, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 2.0,
                    decision_color, 5)

        cv2.imshow('Traffic Analysis', combined_display)

        if writer is not None:
            writer.write(combined_display)

        if cv2.waitKey(1) & 0xFF == ord('q'): break

    # Release resources
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    detect()