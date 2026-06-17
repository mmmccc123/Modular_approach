import Node

class zed_node(Node):
    
    def __init__(self, ):
        super()__init__()
        self. 
        self. 
        self.create_subscription(Image , '/zed/zed_node/left/image_rect_color', self.zed_callback , 5)
        self.pub = self.create_publisher( Image, "/zed_to_YOLO" ,  5)

        self.get_logger().info("zed_node_start")

    def zed_callback(self , message):

        self.pub.publish(message)

        



def main():
    rclpy.init()
    zed_node = zed_node()
    
    thread = threading.Thread(Target = rclpy.spin, args = (node), deamon = True)
    thread.start()


    try:
        rclpy.spin(zed_node)
    except KeyboardInterrupt:
        pass
    finally:
        zed_node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
        
        



