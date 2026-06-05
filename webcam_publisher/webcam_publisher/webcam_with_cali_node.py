import cv2
import yaml
import numpy as np
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from sensor_msgs.msg import CameraInfo
from sensor_msgs.msg import CompressedImage
from cv_bridge import CvBridge


class WebcamPublisher(Node):
    def __init__(self):
        super().__init__('webcam_publisher')

        self.declare_parameter('camera_index', 0)
        self.declare_parameter('frame_id', 'camera_link')
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('fps', 30.0)
        self.declare_parameter('jpeg_quality', 70)

        # Calibration YAML file path
        self.declare_parameter(
            'camera_info_url',
            '/home/turtlebot3/ros2/camera_ws/src/webcam_publisher/config/camera_calibration.yaml'
        )

        self.camera_index = self.get_parameter('camera_index').value
        self.frame_id = self.get_parameter('frame_id').value
        self.width = self.get_parameter('width').value
        self.height = self.get_parameter('height').value
        self.fps = self.get_parameter('fps').value
        self.jpeg_quality = self.get_parameter('jpeg_quality').value
        self.camera_info_url = self.get_parameter('camera_info_url').value

        self.bridge = CvBridge()

        # Raw image publisher
        self.image_pub = self.create_publisher(
            Image,
            '/camera/image_raw',
            10
        )

        # Raw compressed image publisher
        self.compressed_pub = self.create_publisher(
            CompressedImage,
            '/camera/image_raw/compressed',
            10
        )

        # Rectified image publisher
        self.rectified_pub = self.create_publisher(
            Image,
            '/camera/image_rect',
            10
        )

        # Rectified compressed image publisher
        self.rectified_compressed_pub = self.create_publisher(
            CompressedImage,
            '/camera/image_rect/compressed',
            10
        )

        # Camera info publisher
        self.camera_info_pub = self.create_publisher(
            CameraInfo,
            '/camera/camera_info',
            10
        )

        self.camera_info_msg = None

        # Calibration parameters for OpenCV undistortion
        self.camera_matrix = None
        self.dist_coeffs = None

        if self.camera_info_url != '':
            self.camera_info_msg = self.load_camera_info(self.camera_info_url)

        self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap.isOpened():
            self.get_logger().error(f'Cannot open camera index {self.camera_index}')
            raise RuntimeError('Camera open failed')

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)

        self.get_logger().info(f'Actual camera width: {actual_width}')
        self.get_logger().info(f'Actual camera height: {actual_height}')
        self.get_logger().info(f'Actual camera FPS: {actual_fps}')

        timer_period = 1.0 / self.fps
        self.timer = self.create_timer(timer_period, self.publish_frame)

        self.get_logger().info('Webcam publisher started')
        self.get_logger().info('Publishing: /camera/image_raw')
        self.get_logger().info('Publishing: /camera/image_raw/compressed')
        self.get_logger().info('Publishing: /camera/image_rect')
        self.get_logger().info('Publishing: /camera/image_rect/compressed')
        self.get_logger().info('Publishing: /camera/camera_info')

    def load_camera_info(self, yaml_file):
        self.get_logger().info(f'Loading camera calibration file: {yaml_file}')

        try:
            with open(yaml_file, 'r') as file:
                calib_data = yaml.safe_load(file)
        except Exception as e:
            self.get_logger().error(f'Failed to load camera calibration file: {e}')
            return None

        camera_info_msg = CameraInfo()

        camera_info_msg.width = int(calib_data['image_width'])
        camera_info_msg.height = int(calib_data['image_height'])

        camera_info_msg.distortion_model = calib_data.get(
            'distortion_model',
            'plumb_bob'
        )

        camera_info_msg.d = calib_data['distortion_coefficients']['data']
        camera_info_msg.k = calib_data['camera_matrix']['data']
        camera_info_msg.r = calib_data['rectification_matrix']['data']
        camera_info_msg.p = calib_data['projection_matrix']['data']

        # Store calibration parameters for cv2.undistort()
        self.camera_matrix = np.array(camera_info_msg.k, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.array(camera_info_msg.d, dtype=np.float64)

        self.get_logger().info('Camera calibration file loaded successfully')
        self.get_logger().info(f'Camera matrix:\n{self.camera_matrix}')
        self.get_logger().info(f'Distortion coefficients: {self.dist_coeffs}')

        return camera_info_msg

    def make_compressed_msg(self, frame, stamp, frame_id, topic_name='image'):
        encode_param = [
            int(cv2.IMWRITE_JPEG_QUALITY),
            int(self.jpeg_quality)
        ]

        success, encoded_image = cv2.imencode('.jpg', frame, encode_param)

        if not success:
            self.get_logger().warn(f'Failed to encode compressed {topic_name}')
            return None

        compressed_msg = CompressedImage()
        compressed_msg.header.stamp = stamp
        compressed_msg.header.frame_id = frame_id
        compressed_msg.format = 'jpeg'
        compressed_msg.data = encoded_image.tobytes()

        return compressed_msg

    def publish_frame(self):
        success, frame = self.cap.read()

        if not success:
            self.get_logger().warn('Failed to read frame from webcam')
            return

        now = self.get_clock().now().to_msg()

        # --------------------------------------------------
        # 1. Publish raw image
        # --------------------------------------------------
        image_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        image_msg.header.stamp = now
        image_msg.header.frame_id = self.frame_id

        self.image_pub.publish(image_msg)

        # --------------------------------------------------
        # 2. Publish compressed raw image
        # --------------------------------------------------
        raw_compressed_msg = self.make_compressed_msg(
            frame,
            now,
            self.frame_id,
            topic_name='raw image'
        )

        if raw_compressed_msg is not None:
            self.compressed_pub.publish(raw_compressed_msg)

        # --------------------------------------------------
        # 3. Create rectified / calibrated image
        # --------------------------------------------------
        if self.camera_matrix is not None and self.dist_coeffs is not None:
            rectified_frame = cv2.undistort(
                frame,
                self.camera_matrix,
                self.dist_coeffs
            )
        else:
            # If calibration is unavailable, publish original frame as fallback.
            rectified_frame = frame

        # --------------------------------------------------
        # 4. Publish rectified image
        # --------------------------------------------------
        rectified_msg = self.bridge.cv2_to_imgmsg(
            rectified_frame,
            encoding='bgr8'
        )
        rectified_msg.header.stamp = now
        rectified_msg.header.frame_id = self.frame_id

        self.rectified_pub.publish(rectified_msg)

        # --------------------------------------------------
        # 5. Publish compressed rectified image
        # --------------------------------------------------
        rectified_compressed_msg = self.make_compressed_msg(
            rectified_frame,
            now,
            self.frame_id,
            topic_name='rectified image'
        )

        if rectified_compressed_msg is not None:
            self.rectified_compressed_pub.publish(rectified_compressed_msg)

        # --------------------------------------------------
        # 6. Publish camera info
        # --------------------------------------------------
        if self.camera_info_msg is not None:
            camera_info_msg = self.camera_info_msg
            camera_info_msg.header.stamp = now
            camera_info_msg.header.frame_id = self.frame_id

            self.camera_info_pub.publish(camera_info_msg)
        else:
            camera_info_msg = CameraInfo()
            camera_info_msg.header.stamp = now
            camera_info_msg.header.frame_id = self.frame_id
            camera_info_msg.width = frame.shape[1]
            camera_info_msg.height = frame.shape[0]

            self.camera_info_pub.publish(camera_info_msg)

    def destroy_node(self):
        if self.cap.isOpened():
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    node = WebcamPublisher()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()