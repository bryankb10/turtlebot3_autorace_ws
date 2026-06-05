import cv2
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
        self.declare_parameter('jpeg_quality', 80)

        self.camera_index = self.get_parameter('camera_index').value
        self.frame_id = self.get_parameter('frame_id').value
        self.width = self.get_parameter('width').value
        self.height = self.get_parameter('height').value
        self.fps = self.get_parameter('fps').value
        self.jpeg_quality = self.get_parameter('jpeg_quality').value

        self.bridge = CvBridge()

        self.image_pub = self.create_publisher(
            Image,
            '/camera/image_raw',
            10
        )

        self.compressed_pub = self.create_publisher(
            CompressedImage,
            '/camera/image_raw/compressed',
            10
        )

        self.camera_info_pub = self.create_publisher(
            CameraInfo,
            '/camera/camera_info',
            10
        )

        self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap.isOpened():
            self.get_logger().error(f'Cannot open camera index {self.camera_index}')
            raise RuntimeError('Camera open failed')

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        timer_period = 1.0 / self.fps
        self.timer = self.create_timer(timer_period, self.publish_frame)

        self.get_logger().info('Webcam publisher started')
        self.get_logger().info('Publishing: /camera/image_raw')
        self.get_logger().info('Publishing: /camera/image_raw/compressed')
        self.get_logger().info('Publishing: /camera/camera_info')

    def publish_frame(self):
        ret, frame = self.cap.read()

        if not ret:
            self.get_logger().warn('Failed to read frame from webcam')
            return

        now = self.get_clock().now().to_msg()

        # 1. Publish raw image
        image_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        image_msg.header.stamp = now
        image_msg.header.frame_id = self.frame_id
        self.image_pub.publish(image_msg)

        # 2. Publish compressed image
        encode_param = [
            int(cv2.IMWRITE_JPEG_QUALITY),
            int(self.jpeg_quality)
        ]

        success, encoded_image = cv2.imencode('.jpg', frame, encode_param)

        if success:
            compressed_msg = CompressedImage()
            compressed_msg.header.stamp = now
            compressed_msg.header.frame_id = self.frame_id
            compressed_msg.format = 'jpeg'
            compressed_msg.data = encoded_image.tobytes()

            self.compressed_pub.publish(compressed_msg)
        else:
            self.get_logger().warn('Failed to encode compressed image')

        # 3. Publish camera info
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