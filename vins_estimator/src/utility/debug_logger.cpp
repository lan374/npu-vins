#include "debug_logger.h"
#include "../estimator/parameters.h"
#include <ros/ros.h>
#include <sys/stat.h>

DebugLogger& DebugLogger::instance()
{
    static DebugLogger logger;
    return logger;
}

static std::string timestampDirName()
{
    time_t now = time(nullptr);
    struct tm tmv;
    localtime_r(&now, &tmv);
    char buf[64];
    strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tmv);
    return std::string(buf);
}

static bool mkdirRecursive(const std::string& path)
{
    std::string cur;
    size_t i = 0;
    while (i <= path.size())
    {
        cur = path.substr(0, i);
        if (!cur.empty() && cur.back() != '/')
        {
            if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST)
                return false;
        }
        i = path.find('/', i + 1);
        if (i == std::string::npos)
        {
            cur = path;
            if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST)
                return false;
            break;
        }
    }
    return true;
}

void DebugLogger::init()
{
    enabled_ = DEBUG_LOG != 0;
    interval_ = DEBUG_LOG_INTERVAL > 0 ? DEBUG_LOG_INTERVAL : 1;
    if (!enabled_)
        return;

    std::lock_guard<std::mutex> lock(mu_);
    if (openDir())
    {
        openCsv(sensor_f_, "sensor.csv",
                "wall_sec,type,stamp,img0_queue,img1_queue,imu_queue,drop_cnt\n");
        openCsv(tracker_f_, "tracker.csv",
                "cur_time,total_features,tracked_cnt,new_cnt,lost_cnt,"
                "preprocess_ms,lk_ms,detect_ms,mean_flow_px,cold_start_cnt,reverse_reject,"
                "rev_rej_dist_avg,rev_rej_dist_median,rev_rej_frac_near,"
                "h_inliers,h_sub_cnt,h_ms,orb_ms,orb_recover_cnt\n");
        openCsv(estimator_f_, "estimator.csv",
                "header,frame_count,solver_flag,is_key,is_valid,init_status,init_ms,"
                "scale,gx,gy,gz,solver_iters,solver_ms,parallax,"
                "ba_x,ba_y,ba_z,bg_x,bg_y,bg_z,td,feature_count,outlier_cnt\n");
        openCsv(perf_f_, "perf.csv",
                "header,e2e_ms,track_ms,process_ms,solver_ms,marginalization_ms,cpu_user_ms,cpu_sys_ms\n");
        openCsv(accuracy_f_, "accuracy.csv",
                "frame_idx,ts,e_tx,e_ty,e_tz,e_qx,e_qy,e_qz,e_qw,"
                "g_tx,g_ty,g_tz,drift_m,rel_m\n");
        ROS_INFO_STREAM("debug log dir: " << dir_);
    }
    else
    {
        ROS_WARN_STREAM("failed to create debug log dir under OUTPUT_FOLDER");
        enabled_ = false;
    }
}

bool DebugLogger::openDir()
{
    dir_ = OUTPUT_FOLDER + "/log/" + timestampDirName() + "/";
    return mkdirRecursive(dir_);
}

void DebugLogger::openCsv(std::ofstream& ofs, const std::string& fname, const std::string& header)
{
    ofs.open(dir_ + fname, std::ios::out);
    if (ofs.is_open())
        ofs << header;
}

void DebugLogger::close()
{
    std::lock_guard<std::mutex> lock(mu_);
    sensor_f_.close();
    tracker_f_.close();
    estimator_f_.close();
    perf_f_.close();
    accuracy_f_.close();
}

void DebugLogger::logSensor(double wall_sec, const char* type, double stamp,
                            int q0, int q1, int qimu, int drop_cnt)
{
    if (!enabled_) return;
    std::lock_guard<std::mutex> lock(mu_);
    char buf[64];
    snprintf(buf, sizeof(buf), "%.3f,%.6f", wall_sec, stamp);
    sensor_f_ << buf << ',' << type << ',' << q0 << ',' << q1 << ',' << qimu
              << ',' << drop_cnt << '\n';
}

void DebugLogger::logTracker(double cur_time, int total_features, int tracked_cnt, int new_cnt, int lost_cnt,
                             double preprocess_ms, double lk_ms, double detect_ms, double mean_flow_px,
                             int cold_start_cnt, int reverse_reject,
                             double rev_rej_dist_avg, double rev_rej_dist_median, double rev_rej_frac_near,
                             int h_inliers, int h_sub_cnt, double h_ms, double orb_ms, int orb_recover_cnt)
{
    if (!enabled_) return;
    if ((tracker_counter_++ % interval_) != 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    tracker_f_ << cur_time << ',' << total_features << ',' << tracked_cnt << ',' << new_cnt
               << ',' << lost_cnt << ',' << preprocess_ms << ',' << lk_ms << ',' << detect_ms
               << ',' << mean_flow_px << ',' << cold_start_cnt << ',' << reverse_reject
               << ',' << rev_rej_dist_avg << ',' << rev_rej_dist_median << ',' << rev_rej_frac_near
               << ',' << h_inliers << ',' << h_sub_cnt << ',' << h_ms << ',' << orb_ms
               << ',' << orb_recover_cnt << '\n';
}

void DebugLogger::logEstimator(double header, int frame_count, int solver_flag, int is_key, int is_valid,
                               int init_status, double init_ms, double scale,
                               double gx, double gy, double gz,
                               int solver_iters, double solver_ms, double parallax,
                               double ba_x, double ba_y, double ba_z, double bg_x, double bg_y, double bg_z,
                               double td, int feature_count, int outlier_cnt)
{
    if (!enabled_) return;
    if ((estimator_counter_++ % interval_) != 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    estimator_f_ << header << ',' << frame_count << ',' << solver_flag << ',' << is_key
                 << ',' << is_valid << ',' << init_status << ',' << init_ms << ',' << scale
                 << ',' << gx << ',' << gy << ',' << gz
                 << ',' << solver_iters << ',' << solver_ms << ',' << parallax
                 << ',' << ba_x << ',' << ba_y << ',' << ba_z
                 << ',' << bg_x << ',' << bg_y << ',' << bg_z
                 << ',' << td << ',' << feature_count << ',' << outlier_cnt << '\n';
}

void DebugLogger::logPerf(double header, double e2e_ms, double track_ms, double process_ms, double solver_ms, double marginalization_ms,
                          double cpu_user_ms, double cpu_sys_ms)
{
    if (!enabled_) return;
    if ((perf_counter_++ % interval_) != 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    perf_f_ << header << ',' << e2e_ms << ',' << track_ms << ',' << process_ms
            << ',' << solver_ms << ',' << marginalization_ms << ',' << cpu_user_ms << ',' << cpu_sys_ms << '\n';
}

void DebugLogger::logAccuracy(int frame_idx, double ts,
                              double e_tx, double e_ty, double e_tz,
                              double e_qx, double e_qy, double e_qz, double e_qw,
                              double g_tx, double g_ty, double g_tz,
                              double drift_m, double rel_m)
{
    if (!enabled_) return;
    std::lock_guard<std::mutex> lock(mu_);
    accuracy_f_ << frame_idx << ',' << ts
                << ',' << e_tx << ',' << e_ty << ',' << e_tz
                << ',' << e_qx << ',' << e_qy << ',' << e_qz << ',' << e_qw
                << ',' << g_tx << ',' << g_ty << ',' << g_tz
                << ',' << drift_m << ',' << rel_m << '\n';
}
