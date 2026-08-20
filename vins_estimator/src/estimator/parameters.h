/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#pragma once

#include <ros/ros.h>
#include <vector>
#include <eigen3/Eigen/Dense>
#include "../utility/utility.h"
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>
#include <fstream>
#include <map>

using namespace std;

const double FOCAL_LENGTH = 460.0;
const int WINDOW_SIZE = 10;
const int NUM_OF_F = 1000;
//#define UNIT_SPHERE_ERROR

extern double INIT_DEPTH;
extern double MIN_PARALLAX;
extern int ESTIMATE_EXTRINSIC;

extern double ACC_N, ACC_W;
extern double GYR_N, GYR_W;

extern std::vector<Eigen::Matrix3d> RIC;
extern std::vector<Eigen::Vector3d> TIC;
extern Eigen::Vector3d G;

extern double BIAS_ACC_THRESHOLD;
extern double BIAS_GYR_THRESHOLD;
extern double SOLVER_TIME;
extern int NUM_ITERATIONS;
extern std::string EX_CALIB_RESULT_PATH;
extern std::string VINS_RESULT_PATH;
extern std::string OUTPUT_FOLDER;
extern std::string IMU_TOPIC;
extern double TD;
extern int ESTIMATE_TD;
extern int ROLLING_SHUTTER;
extern int ROW, COL;
extern int NUM_OF_CAM;
extern int STEREO;
extern int USE_IMU;
extern int MULTIPLE_THREAD;
// pts_gt for debug purpose;
extern map<int, Eigen::Vector3d> pts_gt;

extern std::string IMAGE0_TOPIC, IMAGE1_TOPIC;
extern std::string FISHEYE_MASK;
extern std::vector<std::string> CAM_NAMES;
extern int MAX_CNT;
extern int MIN_DIST;
extern double F_THRESHOLD;
extern int SHOW_TRACK;
extern int FLOW_BACK;
extern int FREQ;  // VIO processing frequency (Hz), 0 = process every frame as-is
// high-speed tracking: working resolution scale + LK params
extern double TRACK_SCALE;
extern int LK_WINDOW_SIZE;         // LK 光流搜索窗口边长(px, 默认21)：UZH-FPV r3 配置已改 17(indoor -7.5% ATE, outdoor无劣化)；Euroc 等配置显式写 21 防静默继承
extern int LK_MAX_LEVEL;
extern int LK_MIN_SUCCESS;
// CLAHE 双开关：跟踪图与检测图分开控制（KITTI 消融：CLAHE 作用在跟踪图会污染 vel 外推，
// 必须让跟踪用原始图；检测用 CLAHE 图可在高速/低对比度场景提升角点检出）
extern int CLAHE_TRACK_ON;   // 1=跟踪图(LK/反向校验)应用 CLAHE；0=跟踪用原始图(推荐)
extern int CLAHE_DETECT_ON;  // 1=检测图(goodFeaturesToTrack)应用 CLAHE；0=检测用原始图
// homography pre-alignment: 粗 LK 子集拟合帧间单应，作为全量 LK 初始猜测（方案 A）
extern int LK_HOMOGRAPHY;        // 1=启用；0=禁用（默认，保持原行为）
extern int LK_HOMOGRAPHY_SUB;    // 粗 LK 子采样目标点数（间隔采样 prev_pts）
extern double LK_HOMOGRAPHY_TH;  // 单应 RANSAC 内点阈值（工作坐标系像素）
extern double LK_HOMOGRAPHY_MIN_INL; // 单应最小内点率（内点/子集点数），低于则回退原猜测
// ORB 描述子匹配兜底: LK 失败(succ_num<MIN)时用 ORB 匹配恢复跟踪（方案 B）
extern int LK_ORB_FALLBACK;   // 1=启用；0=禁用（默认，保持冷启动重跑）
extern int LK_ORB_MIN_FAIL;   // ORB 恢复触发阈值: 失败点 >= 此值才跑 ORB（默认 8）
// ORB 检测器内部参数（成本优化消融用，默认值=原硬编码值）
extern int LK_ORB_NFEATURES;       // 每图最多关键点数（默认 150）
extern int LK_ORB_NLEVELS;         // 金字塔层数（默认 8；成本优化关键参数）
extern double LK_ORB_SCALE_FACTOR; // 金字塔缩放因子（默认 1.2）
extern int LK_ORB_FAST_THRESHOLD;  // FAST 角点响应阈值（默认 20）
extern double LK_ORB_ROI_MARGIN;   // ROI 裁剪外扩边距（工作坐标系像素，默认 48）
extern int LK_ORB_SCORE_TYPE;      // 0=HARRIS_SCORE; 1=FAST_SCORE（默认 0）
extern int LK_ORB_REFINE;          // 0=直接采用 ORB 匹配点（方案A）；1=ORB 粗恢复后小窗 LK 精修（方案B，默认 0）
extern int LK_ORB_REFINE_WIN;      // 精修 LK 窗口半径（默认 11）
extern int LK_ORB_DOWNSAMPLE;      // 1=ROI 子图 0.5x 降采样后 ORB 检测，关键点坐标 x2 放大回全图（成本优化，默认 0=关闭保持原行为）
extern int LK_ORB_INTERVAL;        // ORB 触发最小帧间隔 N：连续触发帧间至少间隔 N 帧（默认 0=关闭，逐帧可触发）
extern int CERES_NUM_THREADS;      // Ceres 求解线程数：1=确定性（离线消融必须），2~4=生产提速（不可复现）
extern double DETECT_SCALE;        // 新特征检测降采样倍率(0.25~1.0)：0.5=半分辨率检测，面积1/4、耗时约1/4（默认1.0=全分辨率）
extern double LK_ORB_MATCH_RADIUS; // ORB 恢复搜索半径(工作系像素, 默认8.0)：失败点找最近prev ORB点的最大距离
// debug logging
extern int DEBUG_LOG;
extern int DEBUG_LOG_INTERVAL;

// init
extern double INIT_KEEP_SEC;         // 初始化阶段 all_image_frame 保留时长(秒): 0=旧行为(只留滑窗内), >0=保留更长时间以提升尺度可观测性
extern double INIT_MIN_SCALE_COND;   // 尺度方向最小奇异值占比(相对最大奇异值): 低于此值拒绝初始化(尺度不可观测), 0=关闭检查
extern double INIT_VEL_SMOOTH;       // 初始对齐速度平滑正则权重: >0 时对相邻帧速度差加先验 ||v_i+1 - v_i||^2 权重, 打破匀速飞行时速度吸收尺度的退化
extern double INIT_MIN_BUFFER_SEC;   // 初始化要求的最小缓冲时长(秒): 缓冲跨度小于此时长则拒绝初始化, 迫使系统等待更长基线以提升尺度可观测性, 0=关闭

void readParameters(std::string config_file);

enum SIZE_PARAMETERIZATION
{
    SIZE_POSE = 7,
    SIZE_SPEEDBIAS = 9,
    SIZE_FEATURE = 1
};

enum StateOrder
{
    O_P = 0,
    O_R = 3,
    O_V = 6,
    O_BA = 9,
    O_BG = 12
};

enum NoiseOrder
{
    O_AN = 0,
    O_GN = 3,
    O_AW = 6,
    O_GW = 9
};
