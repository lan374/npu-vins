/*******************************************************
 * Debug logging / diagnostics system.
 *
 * Creates <output_path>/log/<YYYYmmdd_HHMMSS>/ and writes 5 CSVs:
 *   sensor.csv    - sensor arrival, queue depth, drop events
 *   tracker.csv   - feature tracker health & timing
 *   estimator.csv - estimator state, solver, biases, init
 *   perf.csv      - end-to-end latency + CPU usage
 *   accuracy.csv  - per-frame ATE/RPE vs GT (dataset test entries)
 *
 * All logging is guarded by DEBUG_LOG; writes are throttled to every
 * DEBUG_LOG_INTERVAL frames (1 = every frame).
 *******************************************************/

#pragma once

#include <string>
#include <fstream>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <sys/time.h>
#include <sys/resource.h>

class DebugLogger
{
  public:
    static DebugLogger& instance();

    // initialize run dir and open CSV files. No-op if DEBUG_LOG==0.
    void init();

    // close all files / flush.
    void close();

    bool enabled() const { return enabled_; }
    int interval() const { return interval_; }

    // ---- per-module row writers (thread-safe) ----
    // sensor.csv
    void logSensor(double wall_sec, const char* type, double stamp, int q0, int q1, int qimu, int drop_cnt);
    // tracker.csv
    void logTracker(double cur_time, int total_features, int tracked_cnt, int new_cnt, int lost_cnt,
                    double preprocess_ms, double lk_ms, double detect_ms, double mean_flow_px,
                    int cold_start_cnt, int reverse_reject,
                    double rev_rej_dist_avg, double rev_rej_dist_median, double rev_rej_frac_near,
                    int h_inliers, int h_sub_cnt, double h_ms, double orb_ms, int orb_recover_cnt);
    // estimator.csv
    void logEstimator(double header, int frame_count, int solver_flag, int is_key, int is_valid,
                      int init_status, double init_ms, double scale, double gx, double gy, double gz,
                      int solver_iters, double solver_ms, double parallax,
                      double ba_x, double ba_y, double ba_z, double bg_x, double bg_y, double bg_z,
                      double td, int feature_count, int outlier_cnt);
    // perf.csv
    void logPerf(double header, double e2e_ms, double track_ms, double process_ms, double solver_ms, double marginalization_ms,
                 double cpu_user_ms, double cpu_sys_ms);
    // accuracy.csv (KITTI dataset test entries; raw est+gt poses for offline evo)
    void logAccuracy(int frame_idx, double ts,
                     double e_tx, double e_ty, double e_tz, double e_qx, double e_qy, double e_qz, double e_qw,
                     double g_tx, double g_ty, double g_tz,
                     double drift_m, double rel_m);

  private:
    DebugLogger() = default;
    bool openDir();
    void openCsv(std::ofstream& ofs, const std::string& fname, const std::string& header);

    bool enabled_ = false;
    int interval_ = 1;
    int tracker_counter_ = 0;
    int estimator_counter_ = 0;
    int perf_counter_ = 0;
    std::string dir_;
    std::mutex mu_;
    std::ofstream sensor_f_, tracker_f_, estimator_f_, perf_f_, accuracy_f_;
};
