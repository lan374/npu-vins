/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#include "parameters.h"
#include "../utility/debug_logger.h"

double INIT_DEPTH;
double MIN_PARALLAX;
double ACC_N, ACC_W;
double GYR_N, GYR_W;

std::vector<Eigen::Matrix3d> RIC;
std::vector<Eigen::Vector3d> TIC;

Eigen::Vector3d G{0.0, 0.0, 9.8};

double BIAS_ACC_THRESHOLD;
double BIAS_GYR_THRESHOLD;
double SOLVER_TIME;
int NUM_ITERATIONS;
int ESTIMATE_EXTRINSIC;
int ESTIMATE_TD;
int ROLLING_SHUTTER;
std::string EX_CALIB_RESULT_PATH;
std::string VINS_RESULT_PATH;
std::string OUTPUT_FOLDER;
std::string IMU_TOPIC;
int ROW, COL;
double TD;
int NUM_OF_CAM;
int STEREO;
int USE_IMU;
int MULTIPLE_THREAD;
std::string MODE;   // 建图/导航模式: "build"/"nav" (与 loop_fusion 的 mode 参数一致)
int INIT_STRICT_EXCITATION;   // 1=激励不足时拒绝初始化(等更多运动), 0=警告继续(默认)
map<int, Eigen::Vector3d> pts_gt;
std::string IMAGE0_TOPIC, IMAGE1_TOPIC;
std::string FISHEYE_MASK;
std::vector<std::string> CAM_NAMES;
int MAX_CNT;
int MIN_DIST;
double F_THRESHOLD;
int SHOW_TRACK;
int FLOW_BACK;
int FREQ;
double TRACK_SCALE;
int LK_WINDOW_SIZE;
int LK_MAX_LEVEL;
int LK_MIN_SUCCESS;
int CLAHE_TRACK_ON;   // 1=跟踪图应用 CLAHE（KITTI: 会污染 vel 外推，一般保持 0）
int CLAHE_DETECT_ON;  // 1=检测图应用 CLAHE（高速/低对比度场景推荐 1）
int LK_HOMOGRAPHY;         // 1=单应预对齐（默认 0）
int LK_HOMOGRAPHY_SUB;     // 粗 LK 子采样点数（默认 40）
double LK_HOMOGRAPHY_TH;   // 单应 RANSAC 内点阈值 px（默认 3.0）
double LK_HOMOGRAPHY_MIN_INL; // 单应最小内点率（默认 0.6）
int LK_ORB_FALLBACK;       // 1=ORB 匹配兜底（默认 0）
int LK_ORB_MIN_FAIL;       // ORB 恢复触发阈值（默认 8）
int LK_ORB_NFEATURES;      // ORB 每图最大关键点数（默认 150）
int LK_ORB_NLEVELS;        // ORB 金字塔层数（默认 8）
double LK_ORB_SCALE_FACTOR;// ORB 金字塔缩放因子（默认 1.2）
int LK_ORB_FAST_THRESHOLD; // ORB FAST 角点响应阈值（默认 20）
double LK_ORB_ROI_MARGIN;  // ORB ROI 裁剪外扩边距 px（默认 48）
int LK_ORB_SCORE_TYPE;     // ORB 打分类型 0=HARRIS 1=FAST（默认 0）
int LK_ORB_REFINE;         // 1=ORB 恢复后小窗 LK 精修（默认 0）
int LK_ORB_REFINE_WIN;     // 精修 LK 窗口半径（默认 11）
int LK_ORB_DOWNSAMPLE;     // ROI ORB 检测是否降采样（默认 0）
int LK_ORB_INTERVAL;       // ORB 触发帧间隔（默认 0）
int CERES_NUM_THREADS;     // Ceres 求解线程数（默认 1=确定性）
double DETECT_SCALE;       // 新特征检测降采样倍率（默认 1.0=全分辨率，负结果保留参数）
double LK_ORB_MATCH_RADIUS; // ORB 恢复搜索半径（工作系像素，默认 8.0）
int DEBUG_LOG;
int DEBUG_LOG_INTERVAL;


template <typename T>
T readParam(ros::NodeHandle &n, std::string name)
{
    T ans;
    if (n.getParam(name, ans))
    {
        ROS_INFO_STREAM("Loaded " << name << ": " << ans);
    }
    else
    {
        ROS_ERROR_STREAM("Failed to load " << name);
        n.shutdown();
    }
    return ans;
}

void readParameters(std::string config_file)
{
    FILE *fh = fopen(config_file.c_str(),"r");
    if(fh == NULL){
        ROS_WARN("config_file dosen't exist; wrong config_file path");
        ROS_BREAK();
        return;          
    }
    fclose(fh);

    cv::FileStorage fsSettings(config_file, cv::FileStorage::READ);
    if(!fsSettings.isOpened())
    {
        std::cerr << "ERROR: Wrong path to settings" << std::endl;
    }

    fsSettings["image0_topic"] >> IMAGE0_TOPIC;
    fsSettings["image1_topic"] >> IMAGE1_TOPIC;
    MAX_CNT = fsSettings["max_cnt"];
    MIN_DIST = fsSettings["min_dist"];
    F_THRESHOLD = fsSettings["F_threshold"];
    SHOW_TRACK = fsSettings["show_track"];
    FLOW_BACK = fsSettings["flow_back"];
    // VIO processing frequency: 0 = 加载每一帧 (raw rate), >0 = target Hz
    if (fsSettings["freq"].empty())
        FREQ = 0;
    else
        FREQ = fsSettings["freq"];
    if (FREQ < 0)
        FREQ = 0;
    ROS_INFO("FREQ: %d", FREQ);
    if (fsSettings["track_scale"].empty())
        TRACK_SCALE = 0.5;
    else
        TRACK_SCALE = fsSettings["track_scale"];
    if (TRACK_SCALE <= 0.0 || TRACK_SCALE > 1.0)
        TRACK_SCALE = 0.5;
    if (fsSettings["lk_window_size"].empty())
        LK_WINDOW_SIZE = 21;  // 默认21=历史稳定值；17仅在UZH-FPV r3配置验证过(indoor -7.5% ATE)，Euroc等配置显式写21防静默继承
    else
        LK_WINDOW_SIZE = fsSettings["lk_window_size"];
    if (fsSettings["lk_max_level"].empty())
        LK_MAX_LEVEL = 3;
    else
        LK_MAX_LEVEL = fsSettings["lk_max_level"];
    if (fsSettings["lk_min_success"].empty())
        LK_MIN_SUCCESS = 10;
    else
        LK_MIN_SUCCESS = fsSettings["lk_min_success"];
    if (fsSettings["clahe_track_on"].empty())
        CLAHE_TRACK_ON = 0;   // 默认 0：跟踪用原始图，避免 CLAHE 污染 vel 外推
    else
        CLAHE_TRACK_ON = fsSettings["clahe_track_on"];
    if (fsSettings["clahe_detect_on"].empty())
        CLAHE_DETECT_ON = 0;  // 默认 0：检测也用原始图（等价关闭 CLAHE）
    else
        CLAHE_DETECT_ON = fsSettings["clahe_detect_on"];
    if (fsSettings["lk_homography"].empty())
        LK_HOMOGRAPHY = 0;  // 默认 0：保持原行为
    else
        LK_HOMOGRAPHY = fsSettings["lk_homography"];
    if (fsSettings["lk_homography_sub"].empty())
        LK_HOMOGRAPHY_SUB = 40;
    else
        LK_HOMOGRAPHY_SUB = fsSettings["lk_homography_sub"];
    if (LK_HOMOGRAPHY_SUB < 1) LK_HOMOGRAPHY_SUB = 1;  // 除零保护
    if (fsSettings["lk_homography_th"].empty())
        LK_HOMOGRAPHY_TH = 3.0;
    else
        LK_HOMOGRAPHY_TH = fsSettings["lk_homography_th"];
    if (fsSettings["lk_homography_min_inl"].empty())
        LK_HOMOGRAPHY_MIN_INL = 0.6;
    else
        LK_HOMOGRAPHY_MIN_INL = fsSettings["lk_homography_min_inl"];
    if (fsSettings["lk_orb_fallback"].empty())
        LK_ORB_FALLBACK = 0;
    else
        LK_ORB_FALLBACK = fsSettings["lk_orb_fallback"];
    if (fsSettings["lk_orb_min_fail"].empty())
        LK_ORB_MIN_FAIL = 8;
    else
        LK_ORB_MIN_FAIL = fsSettings["lk_orb_min_fail"];
    if (LK_ORB_MIN_FAIL < 1) LK_ORB_MIN_FAIL = 1;  // <1 时失败点数 0 也会触发, ROI 负尺寸崩溃
    if (fsSettings["lk_orb_nfeatures"].empty())
        LK_ORB_NFEATURES = 150;
    else
        LK_ORB_NFEATURES = fsSettings["lk_orb_nfeatures"];
    if (LK_ORB_NFEATURES < 1) LK_ORB_NFEATURES = 150;
    if (fsSettings["lk_orb_nlevels"].empty())
        LK_ORB_NLEVELS = 8;
    else
        LK_ORB_NLEVELS = fsSettings["lk_orb_nlevels"];
    if (LK_ORB_NLEVELS < 1) LK_ORB_NLEVELS = 1;  // cv::ORB::create 断言保护
    if (fsSettings["lk_orb_scale_factor"].empty())
        LK_ORB_SCALE_FACTOR = 1.2;
    else
        LK_ORB_SCALE_FACTOR = fsSettings["lk_orb_scale_factor"];
    if (LK_ORB_SCALE_FACTOR <= 1.0) LK_ORB_SCALE_FACTOR = 1.2;
    if (fsSettings["lk_orb_fast_threshold"].empty())
        LK_ORB_FAST_THRESHOLD = 20;
    else
        LK_ORB_FAST_THRESHOLD = fsSettings["lk_orb_fast_threshold"];
    if (fsSettings["lk_orb_roi_margin"].empty())
        LK_ORB_ROI_MARGIN = 48.0;
    else
        LK_ORB_ROI_MARGIN = fsSettings["lk_orb_roi_margin"];
    if (fsSettings["lk_orb_score_type"].empty())
        LK_ORB_SCORE_TYPE = 0;
    else
        LK_ORB_SCORE_TYPE = fsSettings["lk_orb_score_type"];
    if (fsSettings["lk_orb_refine"].empty())
        LK_ORB_REFINE = 0;
    else
        LK_ORB_REFINE = fsSettings["lk_orb_refine"];
    if (fsSettings["lk_orb_refine_win"].empty())
        LK_ORB_REFINE_WIN = 11;
    else
        LK_ORB_REFINE_WIN = fsSettings["lk_orb_refine_win"];
    if (LK_ORB_REFINE_WIN < 3) LK_ORB_REFINE_WIN = 11;  // cv::Size(0,0) LK 断言保护
    if (fsSettings["lk_orb_downsample"].empty())
        LK_ORB_DOWNSAMPLE = 0;  // 默认 0：关闭（ROI 原分辨率检测，保持 r3 行为）
    else
        LK_ORB_DOWNSAMPLE = fsSettings["lk_orb_downsample"];
    if (fsSettings["lk_orb_interval"].empty())
        LK_ORB_INTERVAL = 0;  // 默认 0：关闭（每帧可触发）
    else
        LK_ORB_INTERVAL = fsSettings["lk_orb_interval"];
    // Ceres 线程数：默认 1（确定性基线），生产可设 2~4 提速
    if (fsSettings["ceres_num_threads"].empty())
        CERES_NUM_THREADS = 1;
    else
        CERES_NUM_THREADS = fsSettings["ceres_num_threads"];
    if (CERES_NUM_THREADS < 1) CERES_NUM_THREADS = 1;  // Ceres num_threads<1 未定义行为
    // 新特征检测降采样：默认 1.0 全分辨率（行为不变）；0.5 半分辨率检测（面积1/4，坐标放大回全图）
    // 【负结果 2026-08-19】detect_scale=0.5 实测 ATE 1.44→2.24（超精度红线），
    // detect_ms 4.92→0.87ms(-82%) 但 new_cnt 45→40(-11%)；掩码已随图等比缩放保持分布密度，
    // new_cnt 下降更可能来自 INTER_AREA 平滑削弱角点响应（缩图信息损失）。
    // 结论：精度损失大于算力收益，不采用，参数保留供生产极端场景探索。
    if (fsSettings["detect_scale"].empty())
        DETECT_SCALE = 1.0;
    else
        DETECT_SCALE = fsSettings["detect_scale"];
    if (DETECT_SCALE <= 0.0) DETECT_SCALE = 1.0;
    // ORB 恢复搜索半径：默认 8.0（原硬编码）；增大可覆盖更多失败点（命中率↑），但点距大可能错配
    if (fsSettings["lk_orb_match_radius"].empty())
        LK_ORB_MATCH_RADIUS = 8.0;
    else
        LK_ORB_MATCH_RADIUS = fsSettings["lk_orb_match_radius"];
    ROS_INFO("TRACK_SCALE: %f LK_WINDOW_SIZE: %d LK_MAX_LEVEL: %d LK_MIN_SUCCESS: %d CLAHE_TRACK_ON: %d CLAHE_DETECT_ON: %d LK_HOMOGRAPHY: %d SUB: %d TH: %f MIN_INL: %f LK_ORB_FALLBACK: %d MIN_FAIL: %d NFEAT: %d NLEVELS: %d SCALE: %f FAST_TH: %d ROI: %f SCORE: %d REFINE: %d REFINE_WIN: %d DOWNSAMPLE: %d INTERVAL: %d CERES_THREADS: %d DETECT_SCALE: %f ORB_MATCH_RADIUS: %f",
             TRACK_SCALE, LK_WINDOW_SIZE, LK_MAX_LEVEL, LK_MIN_SUCCESS, CLAHE_TRACK_ON, CLAHE_DETECT_ON, LK_HOMOGRAPHY, LK_HOMOGRAPHY_SUB, LK_HOMOGRAPHY_TH, LK_HOMOGRAPHY_MIN_INL, LK_ORB_FALLBACK, LK_ORB_MIN_FAIL, LK_ORB_NFEATURES, LK_ORB_NLEVELS, LK_ORB_SCALE_FACTOR, LK_ORB_FAST_THRESHOLD, LK_ORB_ROI_MARGIN, LK_ORB_SCORE_TYPE, LK_ORB_REFINE, LK_ORB_REFINE_WIN, LK_ORB_DOWNSAMPLE, LK_ORB_INTERVAL, CERES_NUM_THREADS, DETECT_SCALE, LK_ORB_MATCH_RADIUS);

    // debug logging
    DEBUG_LOG = fsSettings["debug_log"].empty() ? 0 : (int)fsSettings["debug_log"];
    DEBUG_LOG_INTERVAL = fsSettings["debug_log_interval"].empty() ? 1 : (int)fsSettings["debug_log_interval"];
    if (DEBUG_LOG_INTERVAL < 1) DEBUG_LOG_INTERVAL = 1;
    ROS_INFO("DEBUG_LOG: %d DEBUG_LOG_INTERVAL: %d", DEBUG_LOG, DEBUG_LOG_INTERVAL);

    MULTIPLE_THREAD = fsSettings["multiple_thread"];
    // 方案C: 激励不足时是否拒绝初始化(默认0=警告继续, 1=严格等运动)
    if (fsSettings["init_strict_excitation"].empty())
        INIT_STRICT_EXCITATION = 0;
    else
        INIT_STRICT_EXCITATION = fsSettings["init_strict_excitation"];

    USE_IMU = fsSettings["imu"];
    printf("USE_IMU: %d\n", USE_IMU);
    if(USE_IMU)
    {
        fsSettings["imu_topic"] >> IMU_TOPIC;
        printf("IMU_TOPIC: %s\n", IMU_TOPIC.c_str());
        ACC_N = fsSettings["acc_n"];
        ACC_W = fsSettings["acc_w"];
        GYR_N = fsSettings["gyr_n"];
        GYR_W = fsSettings["gyr_w"];
        G.z() = fsSettings["g_norm"];
    }

    SOLVER_TIME = fsSettings["max_solver_time"];
    NUM_ITERATIONS = fsSettings["max_num_iterations"];
    MIN_PARALLAX = fsSettings["keyframe_parallax"];
    MIN_PARALLAX = MIN_PARALLAX / FOCAL_LENGTH;

    fsSettings["output_path"] >> OUTPUT_FOLDER;
    // [建图/导航模式] 与 loop_fusion 的 mode 参数保持一致 (build=建图, nav=导航)。
    // nav 模式下 VIO 输出路径加 _nav 后缀, 避免覆盖建图趟的 vio.csv 评测结果。
    // 存到全局 MODE (统一声明, 便于后续复用/调试)。
    MODE = "build";
    if (!fsSettings["mode"].empty())
    {
        fsSettings["mode"] >> MODE;
        if (MODE == "nav" || MODE == "navigation")
            OUTPUT_FOLDER = OUTPUT_FOLDER + "_nav";
        else if (MODE != "build" && MODE != "mapping")
            ROS_WARN("[MODE] 未知 mode=%s, 按 build 处理", MODE.c_str());
    }
    VINS_RESULT_PATH = OUTPUT_FOLDER + "/vio.csv";
    std::cout << "result path " << VINS_RESULT_PATH << std::endl;
    std::ofstream fout(VINS_RESULT_PATH, std::ios::out);
    fout.close();

    DebugLogger::instance().init();

    ESTIMATE_EXTRINSIC = fsSettings["estimate_extrinsic"];
    if (ESTIMATE_EXTRINSIC == 2)
    {
        ROS_WARN("have no prior about extrinsic param, calibrate extrinsic param");
        RIC.push_back(Eigen::Matrix3d::Identity());
        TIC.push_back(Eigen::Vector3d::Zero());
        EX_CALIB_RESULT_PATH = OUTPUT_FOLDER + "/extrinsic_parameter.csv";
    }
    else 
    {
        if ( ESTIMATE_EXTRINSIC == 1)
        {
            ROS_WARN(" Optimize extrinsic param around initial guess!");
            EX_CALIB_RESULT_PATH = OUTPUT_FOLDER + "/extrinsic_parameter.csv";
        }
        if (ESTIMATE_EXTRINSIC == 0)
            ROS_WARN(" fix extrinsic param ");

        cv::Mat cv_T;
        fsSettings["body_T_cam0"] >> cv_T;
        Eigen::Matrix4d T;
        cv::cv2eigen(cv_T, T);
        RIC.push_back(T.block<3, 3>(0, 0));
        TIC.push_back(T.block<3, 1>(0, 3));
    } 
    
    NUM_OF_CAM = fsSettings["num_of_cam"];
    printf("camera number %d\n", NUM_OF_CAM);

    if(NUM_OF_CAM != 1 && NUM_OF_CAM != 2)
    {
        printf("num_of_cam should be 1 or 2\n");
        assert(0);
    }


    int pn = config_file.find_last_of('/');
    std::string configPath = config_file.substr(0, pn);
    
    std::string cam0Calib;
    fsSettings["cam0_calib"] >> cam0Calib;
    std::string cam0Path = configPath + "/" + cam0Calib;
    CAM_NAMES.push_back(cam0Path);

    if(NUM_OF_CAM == 2)
    {
        STEREO = 1;
        std::string cam1Calib;
        fsSettings["cam1_calib"] >> cam1Calib;
        std::string cam1Path = configPath + "/" + cam1Calib; 
        //printf("%s cam1 path\n", cam1Path.c_str() );
        CAM_NAMES.push_back(cam1Path);
        
        cv::Mat cv_T;
        fsSettings["body_T_cam1"] >> cv_T;
        Eigen::Matrix4d T;
        cv::cv2eigen(cv_T, T);
        RIC.push_back(T.block<3, 3>(0, 0));
        TIC.push_back(T.block<3, 1>(0, 3));
    }

    INIT_DEPTH = 5.0;
    BIAS_ACC_THRESHOLD = 0.1;
    BIAS_GYR_THRESHOLD = 0.1;

    TD = fsSettings["td"];
    ESTIMATE_TD = fsSettings["estimate_td"];
    if (ESTIMATE_TD)
        ROS_INFO_STREAM("Unsynchronized sensors, online estimate time offset, initial td: " << TD);
    else
        ROS_INFO_STREAM("Synchronized sensors, fix time offset: " << TD);

    ROW = fsSettings["image_height"];
    COL = fsSettings["image_width"];
    ROS_INFO("ROW: %d COL: %d ", ROW, COL);

    if(!USE_IMU)
    {
        ESTIMATE_EXTRINSIC = 0;
        ESTIMATE_TD = 0;
        printf("no imu, fix extrinsic param; no time offset calibration\n");
    }

    fsSettings.release();
}
