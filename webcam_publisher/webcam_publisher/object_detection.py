#!/usr/bin/env python3
"""
YOLO Nano Detector Node for ROS2 Jazzy
- Subscribes: /camera/image_rect (Image)
- Publishes:  /yolo/annotated_image (Image)
              /yolo/annotated_image/compressed (CompressedImage)
              /yolo/detections (Detection2DArray)
"""

import cv2
import time
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image, CompressedImage, CameraInfo
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from cv_bridge import CvBridge

import torch
from ultralytics import YOLO


class YoloDetector(Node):
    def __init__(self):
        super().__init__('yolo_detector')

        # ── Parameter Declaration ──────────────────────────────────────
        self.declare_parameter('model_path', 'yolov8n.pt')
        self.declare_parameter('confidence', 0.5)
        self.declare_parameter('iou_threshold', 0.45)
        self.declare_parameter('input_topic', '/camera/image_rect')
        self.declare_parameter('jpeg_quality', 70)
        self.declare_parameter('show_window', False)  # Headless environment (NUC)

        model_path        = self.get_parameter('model_path').value
        self.conf         = self.get_parameter('confidence').value
        self.iou          = self.get_parameter('iou_threshold').value
        self.input_topic  = self.get_parameter('input_topic').value
        self.jpeg_quality = self.get_parameter('jpeg_quality').value
        self.show_window  = self.get_parameter('show_window').value

        # ── CPU Configuration ──────────────────────────────────────────
        # NUC8i7BEH has no NVIDIA GPU → force CPU
        self.device = 'cpu'
        torch.set_num_threads(4)  # Adjust based on available CPU cores

        # ── Model Loading ──────────────────────────────────────────────
        self.get_logger().info(f'Loading YOLO model: {model_path}')
        self.model = YOLO(model_path)
        self.model.to(self.device)
        self.class_names = self.model.names  # {0: 'person', 1: 'bicycle', ...}
        self.get_logger().info(f'Model loaded successfully! Classes: {len(self.class_names)}')

        # ── CvBridge ──────────────────────────────────────────────────
        self.bridge = CvBridge()

        # ── QoS Configuration ─────────────────────────────────────────
        # Match webcam_publisher QoS (depth=10, RELIABLE)
        qos_reliable = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST
        )

        # ── Subscriber ────────────────────────────────────────────────
        self.sub_image = self.create_subscription(
            Image,
            self.input_topic,
            self.image_callback,
            qos_reliable
        )

        # ── Publishers ────────────────────────────────────────────────
        # 1) Annotated image - raw
        self.pub_annotated = self.create_publisher(
            Image,
            '/yolo/annotated_image',
            10
        )

        # 2) Annotated image - compressed (reduces network bandwidth)
        self.pub_annotated_compressed = self.create_publisher(
            CompressedImage,
            '/yolo/annotated_image/compressed',
            10
        )

        # 3) Detection result messages
        self.pub_detections = self.create_publisher(
            Detection2DArray,
            '/yolo/detections',
            10
        )

        # ── FPS Tracking Variables ─────────────────────────────────────
        self._fps_count = 0
        self._fps_start = time.time()
        self._current_fps = 0.0

        self.get_logger().info('=' * 50)
        self.get_logger().info('YOLO Nano Detector started!')
        self.get_logger().info(f'  Subscribe : {self.input_topic}')
        self.get_logger().info(f'  Publish   : /yolo/annotated_image')
        self.get_logger().info(f'  Publish   : /yolo/annotated_image/compressed')
        self.get_logger().info(f'  Publish   : /yolo/detections')
        self.get_logger().info(f'  Device    : {self.device}')
        self.get_logger().info(f'  Confidence: {self.conf}')
        self.get_logger().info('=' * 50)

    # ──────────────────────────────────────────────────────────────────
    def image_callback(self, msg: Image):
        """
        Callback triggered on each incoming image.
        Pipeline: ROS Image -> OpenCV -> YOLO inference -> Visualize -> Publish
        """

        # 1) Convert ROS Image message to OpenCV BGR image
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'imgmsg_to_cv2 failed: {e}')
            return

        # 2) Run YOLO inference
        t_start = time.time()
        results = self.model.predict(
            source=cv_image,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            # classes=[66],       # ← ADD THIS: 66 = keyboard in COCO
            verbose=False
        )
        t_infer = time.time() - t_start

        # 3) Build Detection2DArray message + annotated image
        det_array_msg, annotated_image = self._build_detection_msg(
            msg, results, cv_image
        )

        # 4) Draw FPS / inference overlay
        self._update_fps()
        self._draw_overlay(annotated_image, t_infer)

        # 5) Publish results
        self.pub_detections.publish(det_array_msg)
        self._publish_annotated(annotated_image, msg)

        # 6) Display window (optional)
        if self.show_window:
            cv2.imshow('YOLO Nano - ROS2 Jazzy', annotated_image)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                rclpy.shutdown()

    # ──────────────────────────────────────────────────────────────────
    def _build_detection_msg(
        self,
        msg: Image,
        results,
        cv_image: np.ndarray
    ):
        """
        Convert YOLO results -> Detection2DArray message + annotated image
        """
        det_array = Detection2DArray()
        det_array.header = msg.header  # Sync timestamp with input image

        annotated = cv_image.copy()

        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue

            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf_score      = float(box.conf[0])
                class_id        = int(box.cls[0])
                class_name      = self.class_names.get(class_id, 'unknown')

                # ── Build Detection2D message ──────────────────────
                det = Detection2D()
                det.header = msg.header

                # Bounding box center + size
                det.bbox.center.position.x = (x1 + x2) / 2.0
                det.bbox.center.position.y = (y1 + y2) / 2.0
                det.bbox.size_x = float(x2 - x1)
                det.bbox.size_y = float(y2 - y1)

                # Class ID + confidence score
                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = str(class_id)
                hyp.hypothesis.score    = conf_score
                det.results.append(hyp)

                det_array.detections.append(det)

                # ── Draw bounding box ──────────────────────────────
                color = self._class_color(class_id)
                cv2.rectangle(
                    annotated,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    color, 2
                )

                # Label background for readability
                label = f'{class_name} {conf_score:.2f}'
                (lw, lh), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                cv2.rectangle(
                    annotated,
                    (int(x1), int(y1) - lh - 6),
                    (int(x1) + lw, int(y1)),
                    color, -1  # Filled background
                )
                cv2.putText(
                    annotated, label,
                    (int(x1), int(y1) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1  # White text
                )

        return det_array, annotated

    # ──────────────────────────────────────────────────────────────────
    def _draw_overlay(self, image: np.ndarray, t_infer: float):
        """Draw FPS / inference time / device info in the top-left corner"""
        lines = [
            f'FPS    : {self._current_fps:.1f}',
            f'Infer  : {t_infer * 1000:.1f} ms',
            f'Device : {self.device.upper()}',
        ]
        for i, line in enumerate(lines):
            cv2.putText(
                image, line,
                (8, 22 + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 0), 2
            )

    # ──────────────────────────────────────────────────────────────────
    def _publish_annotated(self, annotated: np.ndarray, original_msg: Image):
        """Publish annotated image as both raw Image and CompressedImage"""
        stamp    = original_msg.header.stamp
        frame_id = original_msg.header.frame_id

        # Raw Image
        try:
            ann_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            ann_msg.header.stamp    = stamp
            ann_msg.header.frame_id = frame_id
            self.pub_annotated.publish(ann_msg)
        except Exception as e:
            self.get_logger().error(f'Failed to publish annotated image: {e}')

        # CompressedImage (JPEG)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)]
        success, encoded = cv2.imencode('.jpg', annotated, encode_param)
        if success:
            comp_msg = CompressedImage()
            comp_msg.header.stamp    = stamp
            comp_msg.header.frame_id = frame_id
            comp_msg.format = 'jpeg'
            comp_msg.data   = encoded.tobytes()
            self.pub_annotated_compressed.publish(comp_msg)

    # ──────────────────────────────────────────────────────────────────
    def _update_fps(self):
        """Calculate and log FPS every second"""
        self._fps_count += 1
        elapsed = time.time() - self._fps_start
        if elapsed >= 1.0:
            self._current_fps = self._fps_count / elapsed
            self._fps_count   = 0
            self._fps_start   = time.time()
            self.get_logger().info(f'FPS: {self._current_fps:.1f}')

    # ──────────────────────────────────────────────────────────────────
    def _class_color(self, class_id: int):
        """Return a unique, reproducible BGR color per class ID"""
        np.random.seed(class_id + 42)
        return tuple(int(c) for c in np.random.randint(80, 255, 3))

    # ──────────────────────────────────────────────────────────────────
    def destroy_node(self):
        if self.show_window:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = YoloDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Keyboard interrupt - shutting down...')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()