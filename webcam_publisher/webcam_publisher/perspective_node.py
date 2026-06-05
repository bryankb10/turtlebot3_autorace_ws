import cv2
import numpy as np
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from sensor_msgs.msg import CompressedImage
from cv_bridge import CvBridge


class PerspectiveViewNode(Node):
    def __init__(self):
        super().__init__('perspective_view_node')

        # self.declare_parameter('input_topic', '/camera/image_raw')
        self.declare_parameter('input_topic', '/camera/image_rect')
        self.declare_parameter('output_topic', '/camera/perspective/image_raw')
        self.declare_parameter('compressed_output_topic', '/camera/perspective/image_raw/compressed')
        self.declare_parameter('frame_id', 'camera_perspective_link')
        self.declare_parameter('jpeg_quality', 70)

        self.input_topic = self.get_parameter('input_topic').value
        self.output_topic = self.get_parameter('output_topic').value
        self.compressed_output_topic = self.get_parameter('compressed_output_topic').value
        self.frame_id = self.get_parameter('frame_id').value
        self.jpeg_quality = self.get_parameter('jpeg_quality').value

        self.bridge = CvBridge()

        self.image_sub = self.create_subscription(
            Image,
            self.input_topic,
            self.image_callback,
            10
        )

        self.image_pub = self.create_publisher(
            Image,
            self.output_topic,
            10
        )

        self.compressed_pub = self.create_publisher(
            CompressedImage,
            self.compressed_output_topic,
            10
        )

        self.get_logger().info('Wide perspective view node started')
        self.get_logger().info(f'Subscribing: {self.input_topic}')
        self.get_logger().info(f'Publishing: {self.output_topic}')
        self.get_logger().info(f'Publishing: {self.compressed_output_topic}')

    def image_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'cv_bridge error: {e}')
            return

        height, width = frame.shape[:2]

        # Wide-range source points
        # Order: top-left, top-right, bottom-right, bottom-left
        src_points = np.float32([
            [width * 0.30, height * 0.50],   # top-left
            [width * 0.70, height * 0.50],   # top-right
            [width * 1.00, height * 1.00],   # bottom-right
            [width * 0.00, height * 1.00],   # bottom-left
        ])

        # Destination points
        # Transform the selected trapezoid into a rectangle
        dst_points = np.float32([
            [0, 0],                          # top-left
            [width, 0],                      # top-right
            [width, height],                 # bottom-right
            [0, height],                     # bottom-left
        ])

        matrix = cv2.getPerspectiveTransform(src_points, dst_points)

        perspective_frame = cv2.warpPerspective(
            frame,
            matrix,
            (width, height)
        )

        now = self.get_clock().now().to_msg()

        # Publish raw perspective image
        out_msg = self.bridge.cv2_to_imgmsg(
            perspective_frame,
            encoding='bgr8'
        )
        out_msg.header.stamp = now
        out_msg.header.frame_id = self.frame_id

        self.image_pub.publish(out_msg)

        # Publish compressed perspective image
        encode_param = [
            int(cv2.IMWRITE_JPEG_QUALITY),
            int(self.jpeg_quality)
        ]

        success, encoded_image = cv2.imencode(
            '.jpg',
            perspective_frame,
            encode_param
        )

        if success:
            compressed_msg = CompressedImage()
            compressed_msg.header.stamp = now
            compressed_msg.header.frame_id = self.frame_id
            compressed_msg.format = 'jpeg'
            compressed_msg.data = encoded_image.tobytes()

            self.compressed_pub.publish(compressed_msg)
        else:
            self.get_logger().warn('Failed to encode compressed perspective image')


def main(args=None):
    rclpy.init(args=args)

    node = PerspectiveViewNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()