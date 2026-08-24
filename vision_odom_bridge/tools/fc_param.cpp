// fc_param.cpp - 用 C MAVLink 库读写飞控参数 (绕过 pymavlink post_message 兼容问题)
// 用法: fc_param <serial_port> <baud> get <param_name> | set <param_name> <value>
// 编译: g++ -std=c++14 fc_param.cpp -I<third_party> -lboost_system -lpthread -o fc_param

#include <boost/asio.hpp>
#include <cstring>
#include <cstdio>
#include <string>
#include <thread>
#include <chrono>
#include <mavlink/common/mavlink.h>

static boost::asio::io_service io;
static boost::asio::serial_port* ser = nullptr;

void send(const mavlink_message_t& msg)
{
    uint8_t buf[MAVLINK_MAX_PACKET_LEN];
    uint16_t len = mavlink_msg_to_send_buffer(buf, &msg);
    boost::asio::write(*ser, boost::asio::buffer(buf, len));
}

bool read_msg(mavlink_message_t& msg, int timeout_ms)
{
    mavlink_status_t status;
    uint8_t byte;
    auto start = std::chrono::steady_clock::now();
    while (std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - start).count() < timeout_ms)
    {
        size_t n = ser->read_some(boost::asio::buffer(&byte, 1));
        if (n && mavlink_parse_char(MAVLINK_COMM_0, byte, &msg, &status) == 1)
            return true;
    }
    return false;
}

int main(int argc, char** argv)
{
    if (argc < 4) {
        printf("usage: %s <port> <baud> get <name> | set <name> <val>\n", argv[0]);
        return 1;
    }
    std::string port = argv[1];
    int baud = atoi(argv[2]);
    std::string op = argv[3];
    std::string pname = argv[4];

    ser = new boost::asio::serial_port(io);
    try {
        ser->open(port);
        ser->set_option(boost::asio::serial_port_base::baud_rate(baud));
        ser->set_option(boost::asio::serial_port_base::character_size(8));
        ser->set_option(boost::asio::serial_port_base::parity(boost::asio::serial_port_base::parity::none));
        ser->set_option(boost::asio::serial_port_base::stop_bits(boost::asio::serial_port_base::stop_bits::one));
    } catch (std::exception& e) {
        printf("open %s failed: %s\n", port.c_str(), e.what());
        return 1;
    }

    // 等心跳
    mavlink_message_t msg;
    bool got_hb = false;
    auto start = std::chrono::steady_clock::now();
    while (std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::steady_clock::now() - start).count() < 5)
    {
        if (read_msg(msg, 1000) && msg.msgid == MAVLINK_MSG_ID_HEARTBEAT) { got_hb = true; break; }
    }
    if (!got_hb) { printf("no heartbeat\n"); return 1; }

    // 心跳参数: 用 HEARTBEAT 的 sysid/compid
    uint8_t sysid = msg.sysid, compid = msg.compid;

    if (op == "get") {
        mavlink_msg_param_request_read_pack(sysid, compid, &msg, 1, 1, pname.c_str(), -1);
        send(msg);
        // 等 PARAM_VALUE
        for (int i = 0; i < 20; i++) {
            if (read_msg(msg, 1000) && msg.msgid == MAVLINK_MSG_ID_PARAM_VALUE) {
                mavlink_param_value_t pv;
                mavlink_msg_param_value_decode(&msg, &pv);
                printf("%s = %f\n", pv.param_id, pv.param_value);
                return 0;
            }
        }
        printf("param %s not returned\n", pname.c_str());
    } else if (op == "set" && argc >= 6) {
        float val = atof(argv[5]);
        mavlink_msg_param_set_pack(sysid, compid, &msg, 1, 1, pname.c_str(), val, MAV_PARAM_TYPE_REAL32);
        send(msg);
        // 等 PARAM_VALUE 确认
        for (int i = 0; i < 20; i++) {
            if (read_msg(msg, 1000) && msg.msgid == MAVLINK_MSG_ID_PARAM_VALUE) {
                mavlink_param_value_t pv;
                mavlink_msg_param_value_decode(&msg, &pv);
                printf("set %s -> %f (确认 %f)\n", pname.c_str(), val, pv.param_value);
                return 0;
            }
        }
        printf("set %s sent (无确认)\n", pname.c_str());
    }
    delete ser;
    return 0;
}
