// vision_odom_bridge_node.cpp
// 飞控桥: 订阅 VINS/loop_fusion 位姿, 转 ENU->NED, 打包 MAVLink 视觉位姿消息发 ArduPilot
// 支持两个消息 (config 选择):
//   VISION_POSITION_ESTIMATE (id 102): 局部 NED 位置 + 姿态 (验证 EKF3 融合)
//   GLOBAL_VISION_POSITION_ESTIMATE (id 1015): 全局经纬度+高度 (验证经纬度)
// 通信: boost::asio 串口直发 (实机 ttyACM0 / SITL 串口)
//
// 坐标系: VINS world (ENU, x东 y北 z上) -> NED (x北 y东 z下)
//   位置: P_ned = R_enu2ned * (P_enu - origin_enu)  + 原点偏移
//   姿态: 欧拉角 roll/pitch/yaw 从 R_ned 提取

#include <ros/ros.h>
#include <nav_msgs/Odometry.h>
#include <std_msgs/String.h>
#include <boost/asio.hpp>
#include <boost/array.hpp>
#include <Eigen/Dense>
#include <cmath>
#include <string>
#include <memory>

// MAVLink (pymavlink mavgen 生成, v2.0, common 方言含 ardupilot 所需消息)
#include <mavlink/common/mavlink.h>

namespace {

constexpr double D2R = M_PI / 180.0;
constexpr double R2D = 180.0 / M_PI;

// ENU -> NED 旋转矩阵: x_ned = y_enu, y_ned = x_enu, z_ned = -z_enu
const Eigen::Matrix3d R_ENU2NED =
    (Eigen::Matrix3d() << 0, 1, 0,
                          1, 0, 0,
                          0, 0, -1).finished();

// 四元数 (w,x,y,z) -> 旋转矩阵 (VINS 输出是 Eigen::Quaterniond)
Eigen::Matrix3d quatToRot(const Eigen::Quaterniond& q) { return q.toRotationMatrix(); }

// 旋转矩阵 -> roll/pitch/yaw (NED 系, 弧度, ZYX 内旋 = ArduPilot 惯例)
void rotToRPY(const Eigen::Matrix3d& R, double& roll, double& pitch, double& yaw)
{
    // R = Rz(yaw) * Ry(pitch) * Rx(roll)
    roll  = std::atan2(R(2,1), R(2,2));
    pitch = std::asin(-R(2,0));
    yaw   = std::atan2(R(1,0), R(0,0));
}

} // namespace

class VisionOdomBridge
{
public:
    VisionOdomBridge(const ros::NodeHandle& nh, const ros::NodeHandle& pnh)
        : nh_(nh), pnh_(pnh), io_(), serial_(io_)
    {
        // ---- 参数 ----
        pnh_.param<std::string>("odom_topic", odom_topic_, "/loop_fusion/odometry_rect");
        pnh_.param<std::string>("serial_port", serial_port_, "/dev/ttyACM0");
        pnh_.param<int>("baud", baud_, 57600);
        // 消息选择: "vision" = VISION_POSITION_ESTIMATE(102), "global" = GLOBAL_VISION_POSITION_ESTIMATE(1015)
        pnh_.param<std::string>("message", message_, "vision");
        // 建图固定 NED 原点: VIO 系下的原点 (ENU), 用于把 VIO 局部坐标对齐到 NED 原点
        pnh_.param<double>("origin_x", origin_x_, 0.0);
        pnh_.param<double>("origin_y", origin_y_, 0.0);
        pnh_.param<double>("origin_z", origin_z_, 0.0);
        // 经纬度 (global 消息用): 建图原点的经纬度 + 海拔
        pnh_.param<double>("origin_lat", origin_lat_, 0.0);
        pnh_.param<double>("origin_lon", origin_lon_, 0.0);
        pnh_.param<double>("origin_alt", origin_alt_, 0.0);
        // 协方差 (对角, 简化): pos_var m^2, att_var rad^2
        pnh_.param<double>("pos_variance", pos_var_, 0.05);
        pnh_.param<double>("att_variance", att_var_, 0.01);
        // yaw 偏移(度): VINS world yaw=0 起始机头方向 相对 NED 北向 的偏角(绕上轴, 逆时针为正)
        // 建图时标定: 起飞时机头指向北 → yaw_offset=0; 若指向东 → yaw_offset=90 等
        pnh_.param<double>("yaw_offset", yaw_offset_, 0.0);
        pnh_.param<int>("sys_id", sys_id_, 1);
        pnh_.param<int>("comp_id", comp_id_, 1);   // MAV_COMP_ID_VISUAL_INERTIAL_ODOMETRY
        // [断线监控] odometry 超时阈值(s): VIO 掉线超时后告警+降级. 默认 0.5s(期望20Hz, 容忍2帧间隔)
        pnh_.param<double>("odom_timeout", odom_timeout_, 0.5);
        // [频率统计] 状态统计窗口(s): 每周期打印实际发送频率与 VIO 输入频率
        pnh_.param<double>("stat_interval", stat_interval_, 5.0);

        // ---- 通信 (串口 或 TCP, serial_port 以 tcp: 开头则用 TCP) ----
        // 例: /dev/ttyACM0 (串口实机/SITL串口), tcp:127.0.0.1:5762 (SITL SERIAL1)
        use_tcp_ = (serial_port_.find("tcp:") == 0);
        try {
            if (use_tcp_)
            {
                // tcp:ip:port
                std::string addr = serial_port_.substr(4);
                size_t colon = addr.rfind(':');
                std::string ip = addr.substr(0, colon);
                std::string port = addr.substr(colon + 1);
                tcp_sock_.reset(new boost::asio::ip::tcp::socket(io_));
                boost::asio::ip::tcp::resolver resolver(io_);
                boost::asio::connect(*tcp_sock_, resolver.resolve(ip, port));
                ROS_INFO("[FC_BRIDGE] TCP 连接: %s:%s", ip.c_str(), port.c_str());
            }
            else
            {
                serial_.open(serial_port_);
                serial_.set_option(boost::asio::serial_port_base::baud_rate(baud_));
                serial_.set_option(boost::asio::serial_port_base::character_size(8));
                serial_.set_option(boost::asio::serial_port_base::parity(boost::asio::serial_port_base::parity::none));
                serial_.set_option(boost::asio::serial_port_base::stop_bits(boost::asio::serial_port_base::stop_bits::one));
                serial_.set_option(boost::asio::serial_port_base::flow_control(boost::asio::serial_port_base::flow_control::none));
                ROS_INFO("[FC_BRIDGE] 串口打开: %s @ %d baud", serial_port_.c_str(), baud_);
            }
        } catch (const std::exception& e) {
            ROS_ERROR("[FC_BRIDGE] 打开 %s 失败: %s (检查设备权限/是否被占用/端口)", serial_port_.c_str(), e.what());
            serial_open_ = false;
        }

        // ---- 订阅 ----
        sub_odom_ = nh_.subscribe(odom_topic_, 10, &VisionOdomBridge::odomCallback, this);
        // ---- 状态发布 (供上层监控: 频率/断线/降级) ----
        pub_status_ = nh_.advertise<std_msgs::String>("vision_odom_bridge/status", 5);
        // ---- 周期监控 (断线检测 + 频率统计 + 降级处理) ----
        timer_ = nh_.createTimer(ros::Duration(stat_interval_), &VisionOdomBridge::monitorCallback, this);
        last_odom_time_ = ros::Time::now();
        ROS_INFO("[FC_BRIDGE] vision_odom_bridge 启动: 订阅 %s, 消息=%s, 输出=%s, 断线阈值=%.2fs",
                 odom_topic_.c_str(), message_.c_str(), serial_port_.c_str(), odom_timeout_);
    }

    ~VisionOdomBridge()
    {
        if (serial_.is_open()) serial_.close();
        if (tcp_sock_ && tcp_sock_->is_open()) tcp_sock_->close();
    }

private:
    void odomCallback(const nav_msgs::Odometry::ConstPtr& odom)
    {
        // [断线监控] 记录最后 VIO 输入时间, 用于检测掉线
        last_odom_time_ = ros::Time::now();
        odom_received_ = true;
        // [降级] VIO 掉线时停止发送(避免陈旧位姿误导飞控), 恢复后自动重发
        if (degraded_) return;
        // 通信通道检查: TCP 用 socket, 串口用 serial_
        if (!serial_open_) return;
        if (use_tcp_) { if (!tcp_sock_ || !tcp_sock_->is_open()) return; }
        else { if (!serial_.is_open()) return; }

        // ---- VIO 位姿 (ENU) ----
        Eigen::Vector3d P_enu(odom->pose.pose.position.x,
                              odom->pose.pose.position.y,
                              odom->pose.pose.position.z);
        Eigen::Quaterniond q_enu(odom->pose.pose.orientation.w,
                                 odom->pose.pose.orientation.x,
                                 odom->pose.pose.orientation.y,
                                 odom->pose.pose.orientation.z);

        // ---- ENU -> NED (旋转 + 原点偏移) ----
        // 位置: 先减 VIO 系原点, 再旋到 NED
        Eigen::Vector3d P_vio_rel = P_enu - Eigen::Vector3d(origin_x_, origin_y_, origin_z_);
        Eigen::Vector3d P_ned = R_ENU2NED * P_vio_rel;

        // ---- 姿态 ENU -> NED ----
        // 注意: ENU->NED 位置反射矩阵 det=-1, 不能直接 R_ned = R_ENU2NED * R_enu (欧拉角会错, 如 roll 翻转 180°).
        // 正确做法(飞行器, 水平飞行近似):
        //   - roll/pitch: VINS 重力对齐后相对水平面是物理真实, 保留不变
        //   - yaw: VINS world 的 yaw=0 是起始机头方向(自定义), 需用 yaw_offset 参数对齐到 NED 北向
        //     (建图时标定: yaw_offset = VINS起始机头方向 相对 北向 的偏角, 度, 绕上轴正方向)
        //   从 VINS 四元数提取欧拉角
        Eigen::Matrix3d R_enu_att = quatToRot(q_enu);
        double roll_e, pitch_e, yaw_e;
        rotToRPY(R_enu_att, roll_e, pitch_e, yaw_e);
        // ENU->NED 航向: ENU 逆时针绕上轴为正(yaw_e), NED 顺时针绕下轴为正(从北起算).
        // 相对水平面 roll/pitch 在 ENU 与 NED 中物理一致(都是绕水平轴).
        // 最终 NED 姿态: roll/pitch 保留, yaw = yaw_e + yaw_offset_ (旋转到北向参考)
        double roll = roll_e;
        double pitch = pitch_e;
        double yaw = yaw_e + yaw_offset_ * D2R;

        // ---- 协方差 (6x6 上三角, 对角简化为 pos/att 方差) ----
        float cov[21] = {0.f};
        cov[0]  = (float)pos_var_;  // xx
        cov[1]  = 0.f;              // xy
        cov[2]  = (float)pos_var_;  // yy
        cov[3]  = 0.f; cov[4] = 0.f; cov[5] = (float)pos_var_;  // zz
        cov[6]  = (float)att_var_;  // rr (roll)
        cov[7]  = 0.f; cov[8] = 0.f; cov[9] = 0.f; cov[10] = (float)att_var_; // pp
        cov[11] = 0.f; cov[12] = 0.f; cov[13] = 0.f; cov[14] = 0.f; cov[15] = (float)att_var_; // yy
        // 其余为 0

        // 时间戳 (us, 用系统时间; 实机应与飞控时间同步)
        uint64_t usec = (uint64_t)(ros::Time::now().toSec() * 1e6);

        // ---- 打包并发送 ----
        mavlink_message_t msg;
        if (message_ == "global")
        {
            // 1015 GLOBAL_VISION_POSITION_ESTIMATE: 全局位置 (ECEF 米制)
            // 注意: x/y/z 是 Global X/Y/Z 位置[米](ECEF/UTM), 不是经纬度!
            // 转换: origin(lat/lon/alt) -> ECEF 原点, + NED 偏移 -> ECEF 当前位.
            //   ECEF: x=(N+h)cosφcosλ, y=(N+h)cosφsinλ, z=(N(1-e²)+h)sinφ
            const double a = 6378137.0;          // WGS84 长半轴 m
            const double e2 = 6.69437999014e-3;  // WGS84 第一偏心率平方
            double lat_r = origin_lat_ * D2R;
            double lon_r = origin_lon_ * D2R;
            double N = a / std::sqrt(1.0 - e2 * std::sin(lat_r) * std::sin(lat_r));
            // 原点 ECEF
            double ox = (N + origin_alt_) * std::cos(lat_r) * std::cos(lon_r);
            double oy = (N + origin_alt_) * std::cos(lat_r) * std::sin(lon_r);
            double oz = (N * (1.0 - e2) + origin_alt_) * std::sin(lat_r);
            // 当前位置 = 原点 ECEF + NED 偏移旋转到 ECEF
            // NED -> ECEF 旋转 (近似, 在小范围用原点处旋转):
            //   dECEF = R_ned2ecef * P_ned
            //   R_ned2ecef 列: [east, north, up] 在地心处
            Eigen::Vector3d east(-std::sin(lon_r), std::cos(lon_r), 0.0);
            Eigen::Vector3d north(-std::sin(lat_r)*std::cos(lon_r),
                                  -std::sin(lat_r)*std::sin(lon_r), std::cos(lat_r));
            Eigen::Vector3d up(std::cos(lat_r)*std::cos(lon_r),
                               std::cos(lat_r)*std::sin(lon_r), std::sin(lat_r));
            // P_ned = (N,E,D): x=北, y=东, z=下.  ECEF 增量 = 北*north + 东*east - 下*up
            Eigen::Vector3d d_ecef = P_ned.x()*north + P_ned.y()*east - P_ned.z()*up;
            double x = ox + d_ecef.x();
            double y = oy + d_ecef.y();
            double z = oz + d_ecef.z();
            mavlink_msg_global_vision_position_estimate_pack(sys_id_, comp_id_, &msg,
                usec, (float)x, (float)y, (float)z,
                (float)roll, (float)pitch, (float)yaw, cov, 0);
        }
        else if (message_ == "gps")
        {
            // 232 GPS_INPUT: 把视觉定位当 GPS 源发给飞控 (GNSS 拒止时替代 GPS)
            // 关键: 飞控需设 GPS_TYPE=14 (MAV) 才接收 GPS_INPUT!
            //   ArduPilot 4.4 枚举: 5=NMEA, 14=MAV (GPS_INPUT). 设 5 飞控不接收.
            //   实测: GPS_TYPE=14 后, 飞控 GLOBAL_POSITION_INT 反映视觉位置, GPS fix=3, EKF3 融合.
            // EKF3 配置 EK3_SRC1_* = GPS 即可融合 (与真实 GPS 同路径)
            // lat/lon: int32 度*1e7; alt: MSL 米; 速度 NED m/s
            double dlat = P_ned.x() / 111320.0;   // 北向米 -> 纬度增量
            double dlon = P_ned.y() / (111320.0 * std::cos(origin_lat_ * D2R));
            double lat = origin_lat_ + dlat;
            double lon = origin_lon_ + dlon;
            double alt = origin_alt_ - P_ned.z();  // MSL 高度

            // 速度: VINS twist 是 ENU, 转 NED: [vn,ve,vd] = [vy_enu, vx_enu, -vz_enu]
            double vn = odom->twist.twist.linear.y;
            double ve = odom->twist.twist.linear.x;
            double vd = -odom->twist.twist.linear.z;

            // ignore_flags: 填满位置/速度/精度, 忽略可选字段
            // bit0=lat/lon, bit1=alt, bit2=hdop, bit3=vdop, bit4=vn, bit5=ve, bit6=vd,
            // bit7=speed_accuracy, bit8=horiz_accuracy, bit9=vert_accuracy, bit10=satellites_visible
            const uint16_t IGNORE_NONE = 0;  // 全部字段都提供
            const uint8_t FIX_3D = 3;
            const uint8_t SATS_VISIBLE = 10;  // 虚拟卫星数(视觉源无真实卫星)
            const uint16_t YAW_NORTH = 36000; // cdeg, 36000 = 正北

            mavlink_msg_gps_input_pack(sys_id_, comp_id_, &msg,
                usec,               // time_usec
                0,                  // gps_id (0=GPS1)
                IGNORE_NONE,        // ignore_flags
                0,                  // time_week_ms (未知)
                0,                  // time_week (未知)
                FIX_3D,             // fix_type: 3=3D fix
                (int32_t)(lat * 1e7), (int32_t)(lon * 1e7),  // lat/lon 度*1e7
                (float)alt,         // MSL 高度
                (float)pos_var_,    // hdop (用位置方差近似)
                (float)pos_var_,    // vdop
                (float)vn, (float)ve, (float)vd,  // NED 速度
                1.0f,               // speed_accuracy m/s
                (float)std::sqrt(pos_var_),  // horiz_accuracy m
                (float)std::sqrt(pos_var_),  // vert_accuracy m
                SATS_VISIBLE,       // satellites_visible (虚拟)
                YAW_NORTH);         // yaw: 36000=北(未知时用)
        }
        else
        {
            // 102 VISION_POSITION_ESTIMATE: 局部 NED
            mavlink_msg_vision_position_estimate_pack(sys_id_, comp_id_, &msg,
                usec, (float)P_ned.x(), (float)P_ned.y(), (float)P_ned.z(),
                (float)roll, (float)pitch, (float)yaw, cov, 0);
        }

        // 写 (串口或 TCP)
        uint8_t buf[MAVLINK_MAX_PACKET_LEN];
        uint16_t len = mavlink_msg_to_send_buffer(buf, &msg);
        try {
            if (use_tcp_)
                boost::asio::write(*tcp_sock_, boost::asio::buffer(buf, len));
            else
                boost::asio::write(serial_, boost::asio::buffer(buf, len));
        } catch (const std::exception& e) {
            ROS_WARN_THROTTLE(5, "[FC_BRIDGE] 写失败: %s", e.what());
        }

        // 调试日志 (限频)
        static int cnt = 0;
        if ((cnt++ % 50) == 0)
        {
            ROS_INFO("[FC_BRIDGE] 发送 %s: P_ned=(%.2f,%.2f,%.2f) rpy=(%.1f,%.1f,%.1f)deg",
                     message_.c_str(), P_ned.x(), P_ned.y(), P_ned.z(),
                     roll*R2D, pitch*R2D, yaw*R2D);
        }
        // [频率统计] 周期内发送计数
        window_send_count_++;
    }

    // [监控] 周期回调: 断线检测 + 频率统计 + 降级告警 + 状态发布
    void monitorCallback(const ros::TimerEvent&)
    {
        double send_hz = window_send_count_ / stat_interval_;
        window_send_count_ = 0;

        std_msgs::String status;
        double age = (ros::Time::now() - last_odom_time_).toSec();

        if (!odom_received_)
        {
            // 从未收到 VIO 位姿
            status.data = "NO_VIO_INPUT (从未收到 odometry)";
            ROS_WARN_THROTTLE(10, "[FC_BRIDGE] %s: 未收到 odometry, 检查 %s", status.data.c_str(), odom_topic_.c_str());
        }
        else if (age > odom_timeout_)
        {
            // [降级] VIO 掉线: 停止发送(避免陈旧位姿误导飞控) + 告警
            status.data = "VIO_LOST (掉线, 已停止发送, 等待恢复)";
            degraded_ = true;
            ROS_ERROR_THROTTLE(10, "[FC_BRIDGE] %s: 最后收到 %.1fs 前, VIO 掉线! 已停止发送视觉位姿", status.data.c_str(), age);
        }
        else
        {
            if (degraded_)
            {
                ROS_WARN("[FC_BRIDGE] VIO 恢复, 重新发送");
                degraded_ = false;
            }
            char buf[128];
            snprintf(buf, sizeof(buf), "OK (send=%.1fHz, vio_age=%.2fs)", send_hz, age);
            status.data = buf;
            ROS_INFO_THROTTLE(10, "[FC_BRIDGE] %s", buf);
        }
        pub_status_.publish(status);
    }

    ros::NodeHandle nh_, pnh_;
    boost::asio::io_service io_;
    boost::asio::serial_port serial_;
    bool serial_open_ = true;
    bool use_tcp_ = false;
    std::unique_ptr<boost::asio::ip::tcp::socket> tcp_sock_;
    ros::Subscriber sub_odom_;
    ros::Publisher pub_status_;
    ros::Timer timer_;

    std::string odom_topic_, serial_port_, message_;
    int baud_;
    double origin_x_, origin_y_, origin_z_;
    double origin_lat_, origin_lon_, origin_alt_;
    double pos_var_, att_var_;
    double yaw_offset_;
    double odom_timeout_, stat_interval_;
    int sys_id_, comp_id_;

    // [断线监控/降级] 最后收到 VIO 时间 / 是否收到过 / 当前降级 / 周期发送计数
    ros::Time last_odom_time_;
    bool odom_received_ = false;
    bool degraded_ = false;
    long window_send_count_ = 0;
};

int main(int argc, char** argv)
{
    ros::init(argc, argv, "vision_odom_bridge");
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");
    VisionOdomBridge bridge(nh, pnh);
    ros::spin();
    return 0;
}
