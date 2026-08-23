/*******************************************************
 * UZH-FPV 离线确定性测试入口。
 *
 * 从解包的 cam0/*.png + imu.csv 直接驱动 estimator，
 * 不经过 rosbag play / 同步线程 / 实时调度，保证跨 run 确定性。
 *
 * 用法: uzh_offline_test <config.yaml> <data_folder> [seed=N]
 *   data_folder 下须有:
 *     cam0/*.png        (文件名 = 时间戳秒, 如 001398.526170.png)
 *     imu.csv           (t wx wy wz ax ay az)
 *
 * 输出: <output_path>/vio.csv (与 rosbag 版一致: header.t p x y z qx qy qz qw vx vy vz)
 *******************************************************/

#include <iostream>
#include <stdio.h>
#include <opencv2/opencv.hpp>
#include <cmath>
#include <string>
#include <vector>
#include <sstream>
#include <fstream>
#include <algorithm>
#include <sys/stat.h>
#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <cv_bridge/cv_bridge.h>
#include "estimator/estimator.h"
#include "utility/visualization.h"
#include "utility/debug_logger.h"

using namespace std;
using namespace Eigen;

Estimator estimator;

int main(int argc, char **argv)
{
    ros::init(argc, argv, "vins_estimator");
    ros::NodeHandle n("~");
    ros::console::set_logger_level(ROSCONSOLE_DEFAULT_NAME, ros::console::levels::Info);

    cv::RNG &rng = cv::theRNG();
    rng.state = 42;
    for (int i = 0; i < argc; i++)
    {
        string a = argv[i];
        if (a.rfind("seed=", 0) == 0)
            rng.state = (uint64_t)std::stoul(a.substr(5));
    }

    if (argc < 3)
    {
        printf("usage: rosrun vins uzh_offline_test [config file] [data folder]\n");
        return 1;
    }
    string config_file = argv[1];
    string data_folder = argv[2];
    string gps_file = "";
    for (int i = 1; i < argc; i++)
    {
        string a = argv[i];
        if (a.rfind("seed=", 0) == 0)
            continue;
        if (i == 1)
            config_file = a;
        else if (i == 2)
            data_folder = a;
        else
            gps_file = a;
    }
    if (!data_folder.empty() && data_folder.back() != '/')
        data_folder += "/";
    printf("config_file: %s\n", config_file.c_str());
    printf("data folder: %s\n", data_folder.c_str());
    if (!gps_file.empty())
        printf("gps file: %s\n", gps_file.c_str());

    readParameters(config_file);
    estimator.setParameter();
    registerPub(n);

    // ---- 加载 IMU ----
    struct IMUData { double t; double wx, wy, wz, ax, ay, az; };
    vector<IMUData> imu;
    {
        ifstream f(data_folder + "imu.csv");
        if (!f.is_open())
        {
            printf("cannot open %simu.csv\n", data_folder.c_str());
            return 1;
        }
        double t, wx, wy, wz, ax, ay, az;
        while (f >> t >> wx >> wy >> wz >> ax >> ay >> az)
            imu.push_back({t, wx, wy, wz, ax, ay, az});
        printf("loaded %lu IMU msgs\n", imu.size());
    }

    // ---- 加载图像列表 ----
    vector<string> img_files;
    vector<double> img_times;
    {
        string cmd = "ls " + data_folder + "cam0/ | sort";
        FILE *p = popen(cmd.c_str(), "r");
        char buf[512];
        while (fgets(buf, sizeof(buf), p))
        {
            string name(buf);
            name.erase(name.find_last_not_of("\n") + 1);
            if (name.empty())
                continue;
            img_files.push_back(name);
            double t = atof(name.c_str());
            img_times.push_back(t);
        }
        pclose(p);
        printf("loaded %lu images\n", img_files.size());
    }
    if (img_files.empty())
    {
        printf("no images found in %scam0/\n", data_folder.c_str());
        return 1;
    }

    // ---- 输出 ----
    string out_dir = OUTPUT_FOLDER;
    if (!out_dir.empty() && out_dir.back() != '/')
        out_dir += "/";
    mkdir(out_dir.c_str(), 0777);
    FILE *outFile = fopen((out_dir + "vio.csv").c_str(), "w");
    if (outFile == NULL)
        printf("cannot open output %svio.csv\n", out_dir.c_str());

    // ---- 喂数据：setParameter() 已在 MT=1 时自动启动 processThread 跑
    //      processMeasurements（estimator.cpp:118）；主线程只喂 IMU + 图像 ----
    for (size_t i = 0; i < imu.size(); i++)
    {
        const IMUData &m = imu[i];
        estimator.inputIMU(m.t, Vector3d(m.ax, m.ay, m.az), Vector3d(m.wx, m.wy, m.wz));
    }
    printf("fed %lu IMU msgs into queue\n", imu.size());

    // ---- 加载并喂入 GPS (可选) ----
    // 格式: t x y z sigma (世界系坐标)
    if (!gps_file.empty())
    {
        ifstream f(gps_file);
        if (!f.is_open())
        {
            printf("cannot open gps file %s\n", gps_file.c_str());
            return 1;
        }
        double t, x, y, z, sigma;
        int cnt = 0;
        while (f >> t >> x >> y >> z >> sigma)
        {
            estimator.inputGPS(t, Eigen::Vector3d(x, y, z), sigma);
            cnt++;
        }
        printf("loaded %d GPS msgs\n", cnt);
    }

    for (size_t i_img = 0; i_img < img_files.size() && ros::ok(); i_img++)
    {
        double t_img = img_times[i_img];
        // 处理图像（MT=1 时 inputImage 只入 featureBuf，由 processThread 处理）
        string img_path = data_folder + "cam0/" + img_files[i_img];
        cv::Mat im = cv::imread(img_path, cv::IMREAD_GRAYSCALE);
        if (im.empty())
        {
            printf("cannot read %s\n", img_path.c_str());
            continue;
        }
        bool pushed = estimator.inputImage(t_img, im);

        if (outFile != NULL)
        {
            Eigen::Matrix<double, 4, 4> pose;
            // 确定性关键: 只有 push 进优化器的帧才需要等 process 线程处理完再读 pose,
            // 否则读到的 pose 与 process 线程的写入竞争 → 两次运行输出不同。
            // (被 FREQ 门控跳过的帧不 push, pose 不变, 直接读当前 pose 与 MT=0 语义一致)
            if (pushed)
                estimator.waitForProcessed(t_img);
            estimator.getPoseInWorldFrame(pose);
            Eigen::Quaterniond q(pose.block<3, 3>(0, 0));
            fprintf(outFile, "%lld,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                    (long long)(t_img * 1e9), pose(0, 3), pose(1, 3), pose(2, 3),
                    q.w(), q.x(), q.y(), q.z(), 0.0, 0.0, 0.0);
        }
        if (i_img % 100 == 0)
            printf("process image %lu/%lu\n", i_img, img_files.size());
    }
    if (outFile != NULL)
        fclose(outFile);
    // 请求 process 线程退出, 避免析构 join 永久阻塞 (输出已逐帧同步写完)
    if (MULTIPLE_THREAD)
        estimator.requestStop();
    printf("done, wrote %svio.csv\n", out_dir.c_str());
    return 0;
}