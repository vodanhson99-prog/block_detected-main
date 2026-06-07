"""Draw domain detections on frames (no detection imports)."""

import cv2

from block_detected.core.domain import Detection


# Color palette for different class IDs
CLASS_COLORS = [
    (255, 0, 0),     # Block 1: Xanh dương (BGR)
    (0, 255, 255),   # Block 2: Vàng (BGR)
    (192, 192, 192), # Block 3: Bạc (BGR)
    (0, 0, 255),     # Block 4: Đỏ (BGR)
]


def get_color_by_class_id(class_id: int) -> tuple[int, int, int]:
    """Get color based on class_id."""
    return CLASS_COLORS[class_id % len(CLASS_COLORS)]


def draw_detection_boxes(
    frame,
    detections: list[Detection],
    *,
    color: tuple[int, int, int] | None = None,
    thickness: int = 2,
    show_labels: bool = True,
    show_coordinates: bool = True,
    use_class_colors: bool = True,
) -> None:
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        
        # Determine color: use class_id if enabled, otherwise use provided or default
        if use_class_colors:
            box_color = get_color_by_class_id(detection.class_id)
        else:
            box_color = color or (0, 220, 120)
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness)
        
        # Draw red dot at center
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        cv2.circle(frame, (center_x, center_y), 4, (0, 0, 255), -1)
        
        if not show_labels:
            continue
        
        # Build label with coordinates
        w = x2 - x1
        h = y2 - y1
        if show_coordinates:
            label = f"{detection.class_name} {detection.confidence * 100:.1f}% | x={x1} y={y1} w={w} h={h}"
        else:
            label = f"{detection.class_name} {detection.confidence * 100:.1f}%"
        
        label_y = max(y1 - 8, 0)
        cv2.putText(
            frame,
            label,
            (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            box_color,
            2,
            cv2.LINE_AA,
        )
