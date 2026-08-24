/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *
 * Author: Qin Tong (qintonguav@gmail.com)
 *******************************************************/

#include "feature_tracker.h"
#include "../utility/debug_logger.h"
#include <algorithm>
#include <numeric>

bool FeatureTracker::inBorder(const cv::Point2f &pt)
{
    const int BORDER_SIZE = 1;
    int img_x = cvRound(pt.x);
    int img_y = cvRound(pt.y);
    return BORDER_SIZE <= img_x && img_x < col - BORDER_SIZE && BORDER_SIZE <= img_y && img_y < row - BORDER_SIZE;
}

double distance(cv::Point2f pt1, cv::Point2f pt2)
{
    //printf("pt1: %f %f pt2: %f %f\n", pt1.x, pt1.y, pt2.x, pt2.y);
    double dx = pt1.x - pt2.x;
    double dy = pt1.y - pt2.y;
    return sqrt(dx * dx + dy * dy);
}

void reduceVector(vector<cv::Point2f> &v, vector<uchar> status)
{
    int j = 0;
    for (int i = 0; i < int(v.size()); i++)
        if (status[i])
            v[j++] = v[i];
    v.resize(j);
}

void reduceVector(vector<int> &v, vector<uchar> status)
{
    int j = 0;
    for (int i = 0; i < int(v.size()); i++)
        if (status[i])
            v[j++] = v[i];
    v.resize(j);
}

FeatureTracker::FeatureTracker()
{
    stereo_cam = 0;
    n_id = 0;
    hasPrediction = false;
    clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
    orb_frame_cnt = 0;
    orb_last_trigger_cnt = -10000;  // 大负值保证 LK_ORB_INTERVAL 下首帧可触发
}

void FeatureTracker::setMask()
{
    mask = cv::Mat(work_row, work_col, CV_8UC1, cv::Scalar(255));

    // prefer to keep features that are tracked for long time
    vector<pair<int, pair<cv::Point2f, int>>> cnt_pts_id;

    for (unsigned int i = 0; i < cur_pts.size(); i++)
        cnt_pts_id.push_back(make_pair(track_cnt[i], make_pair(cur_pts[i], ids[i])));

    sort(cnt_pts_id.begin(), cnt_pts_id.end(), [](const pair<int, pair<cv::Point2f, int>> &a, const pair<int, pair<cv::Point2f, int>> &b)
         {
            return a.first > b.first;
         });

    cur_pts.clear();
    ids.clear();
    track_cnt.clear();

    int mask_radius = cvRound(MIN_DIST * TRACK_SCALE);
    for (auto &it : cnt_pts_id)
    {
        cv::Point2f pt_work(it.second.first.x * TRACK_SCALE, it.second.first.y * TRACK_SCALE);
        if (mask.at<uchar>(pt_work) == 255)
        {
            cur_pts.push_back(it.second.first);
            ids.push_back(it.second.second);
            track_cnt.push_back(it.first);
            cv::circle(mask, pt_work, mask_radius, 0, -1);
        }
    }
}

double FeatureTracker::distance(cv::Point2f &pt1, cv::Point2f &pt2)
{
    //printf("pt1: %f %f pt2: %f %f\n", pt1.x, pt1.y, pt2.x, pt2.y);
    double dx = pt1.x - pt2.x;
    double dy = pt1.y - pt2.y;
    return sqrt(dx * dx + dy * dy);
}

// 方案 A：帧间单应预对齐。
// 用 prev_pts 的子集（均匀间隔采样 LK_HOMOGRAPHY_SUB 个）在当前帧做粗 LK，
// 拟合帧间单应 H（RANSAC）。返回 H；若内点不足返回空 Mat。
// 调用方把 cur_pts_work 初始猜测替换为 H * prev_pts（全量）。
cv::Mat FeatureTracker::estimateHomography(const vector<cv::Point2f> &prev_pts_work,
                                           vector<cv::Point2f> &cur_pts_work_guess,
                                           int &h_inliers, double &h_reproj_ms, int &h_sub_cnt)
{
    h_inliers = 0;
    h_reproj_ms = 0.0;
    h_sub_cnt = 0;
    if (prev_pts_work.size() < 12)
        return cv::Mat();
    TicToc t_h;
    // 均匀间隔子采样，目标 LK_HOMOGRAPHY_SUB 点
    size_t step = max(size_t(1), prev_pts_work.size() / LK_HOMOGRAPHY_SUB);
    vector<cv::Point2f> sub_prev, sub_cur;
    for (size_t i = 0; i < prev_pts_work.size(); i += step)
    {
        sub_prev.push_back(prev_pts_work[i]);
        sub_cur.push_back(prev_pts_work[i]);
        h_sub_cnt++;
    }
    if (sub_prev.size() < 12)
        return cv::Mat();
    vector<uchar> status;
    vector<float> err;
    cv::calcOpticalFlowPyrLK(prev_track_img, cur_track_img, sub_prev, sub_cur, status, err,
        cv::Size(LK_WINDOW_SIZE, LK_WINDOW_SIZE), LK_MAX_LEVEL,
        cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
        cv::OPTFLOW_USE_INITIAL_FLOW);
    vector<cv::Point2f> ok_prev, ok_cur;
    for (size_t i = 0; i < status.size(); i++)
    {
        if (status[i])
        {
            ok_prev.push_back(sub_prev[i]);
            ok_cur.push_back(sub_cur[i]);
        }
    }
    if (ok_prev.size() < 12)
        return cv::Mat();
    cv::Mat H = cv::findHomography(ok_prev, ok_cur, cv::RANSAC, LK_HOMOGRAPHY_TH * TRACK_SCALE);
    if (H.empty())
        return cv::Mat();
    // 统计内点数（作为 H 质量指标）
    int inl = 0;
    for (size_t i = 0; i < ok_prev.size(); i++)
    {
        cv::Mat p = (cv::Mat_<double>(3, 1) << ok_prev[i].x, ok_prev[i].y, 1.0);
        cv::Mat q = H * p;
        double denom = q.at<double>(2, 0);
        if (fabs(denom) < 1e-9)
            continue;
        double u = q.at<double>(0, 0) / denom;
        double v = q.at<double>(1, 0) / denom;
        if (cv::norm(cv::Point2f(u, v) - ok_cur[i]) <= LK_HOMOGRAPHY_TH * TRACK_SCALE)
            inl++;
    }
    h_inliers = inl;
    // 内点率不足 → 单应不可靠，回退原猜测（不动 cur_pts_work_guess）
    if ((double)inl / ok_prev.size() < LK_HOMOGRAPHY_MIN_INL)
    {
        h_reproj_ms = t_h.toc();
        return cv::Mat();
    }
    // 全量初始猜测 = H * prev_pts
    if (cur_pts_work_guess.size() != prev_pts_work.size())
        cur_pts_work_guess.resize(prev_pts_work.size());
    for (size_t i = 0; i < prev_pts_work.size(); i++)
    {
        cv::Mat p = (cv::Mat_<double>(3, 1) << prev_pts_work[i].x, prev_pts_work[i].y, 1.0);
        cv::Mat q = H * p;
        double denom = q.at<double>(2, 0);
        if (fabs(denom) < 1e-9)
            continue;
        cur_pts_work_guess[i].x = q.at<double>(0, 0) / denom;
        cur_pts_work_guess[i].y = q.at<double>(1, 0) / denom;
    }
    h_reproj_ms = t_h.toc();
    return H;
}

map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> FeatureTracker::trackImage(double _cur_time, const cv::Mat &_img, const cv::Mat &_img1)
{
    TicToc t_r;
    cur_time = _cur_time;
    cur_img = _img;
    row = cur_img.rows;
    col = cur_img.cols;
    work_row = cvRound(row * TRACK_SCALE);
    work_col = cvRound(col * TRACK_SCALE);
    cv::Mat rightImg = _img1;
    orb_frame_cnt++;  // 方案 B：帧计数（LK_ORB_INTERVAL 触发降频用）

    TicToc t_preprocess;
    cv::resize(cur_img, cur_work_img, cv::Size(work_col, work_row), 0, 0, cv::INTER_LINEAR);
    // 跟踪图：仅在 CLAHE_TRACK_ON 时增强；否则与原始工作图共享（浅拷贝，零开销）
    if (CLAHE_TRACK_ON)
    {
        cv::resize(cur_img, cur_track_img, cv::Size(work_col, work_row), 0, 0, cv::INTER_LINEAR);
        clahe->apply(cur_track_img, cur_track_img);
    }
    else
        cur_track_img = cur_work_img;
    // 检测图：仅在 CLAHE_DETECT_ON 时增强
    if (CLAHE_DETECT_ON)
    {
        cv::resize(cur_img, cur_detect_img, cv::Size(work_col, work_row), 0, 0, cv::INTER_LINEAR);
        clahe->apply(cur_detect_img, cur_detect_img);
    }
    else
        cur_detect_img = cur_work_img;
    double preprocess_ms = t_preprocess.toc();

    cur_pts.clear();

    int reverse_reject = 0;
    int cold_start_cnt = 0;
    int orb_recover_cnt = 0;
    double mean_flow_px = 0.0;
    int mean_flow_n = 0;
    int tracked_cnt = 0;
    int lost_cnt = 0;
    int new_cnt = 0;
    double lk_ms = 0.0;
    double detect_ms = 0.0;
    double rev_rej_dist_avg = 0.0, rev_rej_dist_median = 0.0, rev_rej_frac_near = 0.0;
    int h_inliers = 0, h_sub_cnt = 0;
    double h_reproj_ms = 0.0;
    double orb_ms = 0.0;
    cv::Mat h_homography;

    if (prev_pts.size() > 0)
    {
        TicToc t_o;
        vector<uchar> status;
        vector<float> err;
        double dt = cur_time - prev_time;
        if (dt <= 0.0)
            dt = 1e-3;

        vector<cv::Point2f> prev_pts_work(prev_pts.size());
        vector<cv::Point2f> cur_pts_work(prev_pts.size());
        for (size_t i = 0; i < prev_pts.size(); i++)
        {
            prev_pts_work[i] = cv::Point2f(prev_pts[i].x * TRACK_SCALE, prev_pts[i].y * TRACK_SCALE);
            // 高速场景初始猜测：优先估计器预测，否则用上帧位置（原版 VINS 行为）
            if (hasPrediction && predict_pts.size() == prev_pts.size())
            {
                cur_pts_work[i] = cv::Point2f(predict_pts[i].x * TRACK_SCALE, predict_pts[i].y * TRACK_SCALE);
            }
            else
            {
                cur_pts_work[i] = prev_pts_work[i];
            }
            cur_pts_work[i].x = std::min(std::max(cur_pts_work[i].x, 1.0f), float(work_col - 2));
            cur_pts_work[i].y = std::min(std::max(cur_pts_work[i].y, 1.0f), float(work_row - 2));
        }

        // 方案 A：单应预对齐（LK_HOMOGRAPHY=1 时）。
        // 用子集粗 LK 拟合帧间单应 H，将全量初始猜测替换为 H*prev_pts，
        // 缩小全量 LK 搜索范围（高速大位移时显著）。内点不足则回退原猜测。
        if (LK_HOMOGRAPHY)
        {
            h_homography = estimateHomography(prev_pts_work, cur_pts_work, h_inliers, h_reproj_ms, h_sub_cnt);
            for (size_t i = 0; i < cur_pts_work.size(); i++)
            {
                cur_pts_work[i].x = std::min(std::max(cur_pts_work[i].x, 1.0f), float(work_col - 2));
                cur_pts_work[i].y = std::min(std::max(cur_pts_work[i].y, 1.0f), float(work_row - 2));
            }
        }
        cv::calcOpticalFlowPyrLK(prev_track_img, cur_track_img, prev_pts_work, cur_pts_work, status, err,
            cv::Size(LK_WINDOW_SIZE, LK_WINDOW_SIZE), LK_MAX_LEVEL,
            cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
            cv::OPTFLOW_USE_INITIAL_FLOW);

        int succ_num = 0;
        for (size_t i = 0; i < status.size(); i++)
            if (status[i])
                succ_num++;
        if (succ_num < LK_MIN_SUCCESS)
        {
            // 冷启动重跑，扩大搜索范围
            cold_start_cnt = 1;
            cur_pts_work = prev_pts_work;
            cv::calcOpticalFlowPyrLK(prev_track_img, cur_track_img, prev_pts_work, cur_pts_work, status, err,
                cv::Size(LK_WINDOW_SIZE, LK_WINDOW_SIZE), LK_MAX_LEVEL);
        }

        // reverse check
        if(FLOW_BACK)
        {
            vector<uchar> reverse_status;
            vector<cv::Point2f> reverse_pts = prev_pts_work;
            cv::calcOpticalFlowPyrLK(cur_track_img, prev_track_img, cur_pts_work, reverse_pts, reverse_status, err,
                cv::Size(LK_WINDOW_SIZE, LK_WINDOW_SIZE), LK_MAX_LEVEL,
                cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
                cv::OPTFLOW_USE_INITIAL_FLOW);
            float rev_thresh = 0.5f * TRACK_SCALE;
            vector<double> rejected_dists;
            for(size_t i = 0; i < status.size(); i++)
            {
                if(status[i] && reverse_status[i] && distance(prev_pts_work[i], reverse_pts[i]) <= rev_thresh)
                    status[i] = 1;
                else
                {
                    if (status[i])
                    {
                        reverse_reject++;
                        double d = distance(prev_pts_work[i], reverse_pts[i]);
                        rejected_dists.push_back(d);
                    }
                    status[i] = 0;
                }
            }
            if (!rejected_dists.empty())
            {
                std::sort(rejected_dists.begin(), rejected_dists.end());
                rev_rej_dist_avg = std::accumulate(rejected_dists.begin(), rejected_dists.end(), 0.0)
                                   / rejected_dists.size();
                rev_rej_dist_median = rejected_dists[rejected_dists.size() / 2];
                int near_cnt = 0;
                for (double d : rejected_dists)
                    if (d <= rev_thresh * 1.5)
                        near_cnt++;
                rev_rej_frac_near = static_cast<double>(near_cnt) / rejected_dists.size();
            }
        }

        // 方案 B：反向校验剔除的点用 ORB 描述子匹配恢复（LK 匹配了但反向不过 →
        // 大概率大位移/外观变化，ORB 不依赖平面假设与搜索窗口，天然处理大位移）
        if (LK_ORB_FALLBACK)
        {
            int failed_cnt = 0;
            for (size_t i = 0; i < status.size(); i++)
                if (!status[i])
                    failed_cnt++;
            // 方案 B：触发降频（LK_ORB_INTERVAL>0 时连续触发帧间至少间隔 N 帧）。
            // 间隔内被跳过的失败点 status 保持 0（不恢复），用原 LK 结果。
            bool orb_interval_ok = (LK_ORB_INTERVAL <= 0) || (orb_frame_cnt - orb_last_trigger_cnt >= LK_ORB_INTERVAL);
            if (failed_cnt >= LK_ORB_MIN_FAIL && orb_interval_ok)
            {
                TicToc t_orb;
                // 懒初始化 ORB 检测器（参数化，默认=原硬编码值）
                if (orb_detector.empty())
                {
                    int orb_score = (LK_ORB_SCORE_TYPE == 1) ? cv::ORB::FAST_SCORE : cv::ORB::HARRIS_SCORE;
                    orb_detector = cv::ORB::create(LK_ORB_NFEATURES, (float)LK_ORB_SCALE_FACTOR, LK_ORB_NLEVELS,
                        31, 0, 2, (cv::ORB::ScoreType)orb_score, 31, LK_ORB_FAST_THRESHOLD);
                }
                // ROI 裁剪替代掩码：ORB 掩码不省检测（仍全图扫描金字塔），
                // 只对失败点邻域包围盒做检测才真正降低面积成本。
                // 失败点 prev 位置求 bbox，外扩 LK_ORB_ROI_MARGIN(+patchSize/2)，prev/cur 共用同一 ROI。
                int min_x = work_col, min_y = work_row, max_x = -1, max_y = -1;
                for (size_t i = 0; i < prev_pts_work.size(); i++)
                {
                    if (status[i])
                        continue;
                    int px = cvRound(prev_pts_work[i].x);
                    int py = cvRound(prev_pts_work[i].y);
                    min_x = std::min(min_x, px);
                    min_y = std::min(min_y, py);
                    max_x = std::max(max_x, px);
                    max_y = std::max(max_y, py);
                }
                int roi_margin = cvRound(LK_ORB_ROI_MARGIN) + 15;  // 15 = patchSize/2，防描述子越界
                min_x = std::max(0, min_x - roi_margin);
                min_y = std::max(0, min_y - roi_margin);
                max_x = std::min(work_col - 1, max_x + roi_margin);
                max_y = std::min(work_row - 1, max_y + roi_margin);
                // 守卫: 失败点 bbox 退化为负尺寸(理论不应发生, 防御)时跳过 ORB 恢复
                bool orb_roi_valid = (max_x >= min_x && max_y >= min_y);
                if (orb_roi_valid)
                {
                cv::Rect orb_roi(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1);
                cv::Mat prev_roi = prev_track_img(orb_roi);
                cv::Mat cur_roi = cur_track_img(orb_roi);
                double prev_roi_scale_x = 1.0, prev_roi_scale_y = 1.0;
                double cur_roi_scale_x = 1.0, cur_roi_scale_y = 1.0;
                // 方案 B：ROI 子图 0.5x 降采样后检测（LK_ORB_DOWNSAMPLE=1）。
                // 检测面积降到 1/4，ORB 金字塔检测成本近似减半以上；patchSize=31 在 0.5x 图上
                // 覆盖原图 62px 区域，描述子尺度略大但匹配仍在同一缩放下进行，可接受。
                if (LK_ORB_DOWNSAMPLE)
                {
                    cv::Mat prev_roi_ds, cur_roi_ds;
                    cv::resize(prev_roi, prev_roi_ds, cv::Size(), 0.5, 0.5, cv::INTER_LINEAR);
                    cv::resize(cur_roi, cur_roi_ds, cv::Size(), 0.5, 0.5, cv::INTER_LINEAR);
                    prev_roi_scale_x = static_cast<double>(prev_roi.cols) / prev_roi_ds.cols;
                    prev_roi_scale_y = static_cast<double>(prev_roi.rows) / prev_roi_ds.rows;
                    cur_roi_scale_x = static_cast<double>(cur_roi.cols) / cur_roi_ds.cols;
                    cur_roi_scale_y = static_cast<double>(cur_roi.rows) / cur_roi_ds.rows;
                    prev_roi = prev_roi_ds;
                    cur_roi = cur_roi_ds;
                }
                vector<cv::KeyPoint> kp_prev, kp_cur;
                cv::Mat desc_prev, desc_cur;
                orb_detector->detectAndCompute(prev_roi, cv::noArray(), kp_prev, desc_prev);
                orb_detector->detectAndCompute(cur_roi, cv::noArray(), kp_cur, desc_cur);
                // 关键点坐标缩放回 ROI 全分辨率后偏移回全图（匹配/恢复循环都用全图坐标）
                for (auto &k : kp_prev)
                {
                    if (LK_ORB_DOWNSAMPLE)
                    {
                        // 使用实际 resize 尺寸做像素中心逆映射，覆盖奇数 ROI 的舍入情况。
                        k.pt.x = static_cast<float>((k.pt.x + 0.5) * prev_roi_scale_x - 0.5);
                        k.pt.y = static_cast<float>((k.pt.y + 0.5) * prev_roi_scale_y - 0.5);
                    }
                    k.pt.x += orb_roi.x;
                    k.pt.y += orb_roi.y;
                }
                for (auto &k : kp_cur)
                {
                    if (LK_ORB_DOWNSAMPLE)
                    {
                        k.pt.x = static_cast<float>((k.pt.x + 0.5) * cur_roi_scale_x - 0.5);
                        k.pt.y = static_cast<float>((k.pt.y + 0.5) * cur_roi_scale_y - 0.5);
                    }
                    k.pt.x += orb_roi.x;
                    k.pt.y += orb_roi.y;
                }
vector<cv::DMatch> good;
                if (desc_prev.rows >= 8 && desc_cur.rows >= 8)
                    {
                        cv::BFMatcher matcher(cv::NORM_HAMMING, true);
                        vector<cv::DMatch> matches;
                        matcher.match(desc_prev, desc_cur, matches);
                        if (!matches.empty())
                        {
                            vector<float> dists;
                            for (auto &m : matches)
                                dists.push_back(m.distance);
                            std::sort(dists.begin(), dists.end());
                            float thresh = dists[std::min<int>(dists.size() - 1, dists.size() * 3 / 4)];
                            for (auto &m : matches)
                                if (m.distance <= thresh)
                                    good.push_back(m);
                        }
                    }
                // 对每个被剔除点：找最近 prev ORB 点，取其 cur 匹配覆盖
                vector<int> refined_idx;
                for (size_t i = 0; i < prev_pts_work.size(); i++)
                {
                    if (status[i])
                        continue;
                    float best_d = FLT_MAX;
                    int best_k = -1;
                    for (size_t k = 0; k < kp_prev.size(); k++)
                    {
                        float d = cv::norm(prev_pts_work[i] - kp_prev[k].pt);
                        if (d < best_d)
                        {
                            best_d = d;
                            best_k = (int)k;
                        }
                    }
                    if (best_k < 0 || best_d > LK_ORB_MATCH_RADIUS * TRACK_SCALE)
                        continue;
                    for (auto &m : good)
                    {
                        if (m.queryIdx == best_k)
                        {
                            cv::Point2f cand = kp_cur[m.trainIdx].pt;
                            // 去重: 与已跟踪点或本次已恢复点距离过近(MIN_DIST)则放弃,
                            // 避免同一像素位置出现多个不同 id 特征(单个 trainIdx 可被多个失败点匹配)
                            float min_dist = MIN_DIST * TRACK_SCALE;
                            bool too_close = false;
                            for (size_t j = 0; j < prev_pts_work.size() && !too_close; j++)
                            {
                                if (status[j] && j != i)
                                {
                                    float dj = cv::norm(cur_pts_work[j] - cand);
                                    if (dj < min_dist)
                                        too_close = true;
                                }
                            }
                            if (too_close)
                                break;
                            cur_pts_work[i] = cand;
                            status[i] = 1;
                            orb_recover_cnt++;
                            refined_idx.push_back((int)i);
                            break;
                        }
                    }
                }
                // 方案 B：ORB 粗恢复后，小窗 LK 精修（恢复点是整像素匹配，LK 可收敛到亚像素）。
                // 精修失败则回退 ORB 恢复点（保持 status=1）。
                if (LK_ORB_REFINE && !refined_idx.empty())
                {
                    vector<cv::Point2f> rf_prev, rf_cur;
                    for (int idx : refined_idx)
                    {
                        rf_prev.push_back(prev_pts_work[idx]);
                        rf_cur.push_back(cur_pts_work[idx]);
                    }
                    vector<uchar> rf_status;
                    vector<float> rf_err;
                    cv::calcOpticalFlowPyrLK(prev_track_img, cur_track_img, rf_prev, rf_cur, rf_status, rf_err,
                        cv::Size(LK_ORB_REFINE_WIN, LK_ORB_REFINE_WIN), 1,
                        cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
                        cv::OPTFLOW_USE_INITIAL_FLOW);
                    for (size_t k = 0; k < rf_status.size(); k++)
                        if (rf_status[k])
                            cur_pts_work[refined_idx[k]] = rf_cur[k];
                }
                // ORB 尝试完成后更新间隔计数；interval 限制的是昂贵检测尝试频率。
                orb_last_trigger_cnt = orb_frame_cnt;
                orb_ms = t_orb.toc();
                }  // if(orb_roi_valid)
            }
        }

        // 工作坐标系结果还原到全分辨率
        cur_pts.resize(cur_pts_work.size());
        for (size_t i = 0; i < cur_pts_work.size(); i++)
        {
            cur_pts[i].x = cur_pts_work[i].x / TRACK_SCALE;
            cur_pts[i].y = cur_pts_work[i].y / TRACK_SCALE;
        }

        for (int i = 0; i < int(cur_pts.size()); i++)
            if (status[i] && !inBorder(cur_pts[i]))
                status[i] = 0;
        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(ids, status);
        reduceVector(track_cnt, status);
        for (size_t i = 0; i < cur_pts.size() && i < prev_pts.size(); i++)
        {
            mean_flow_px += cv::norm(cur_pts[i] - prev_pts[i]);
            mean_flow_n++;
        }
        ROS_DEBUG("temporal optical flow costs: %fms", t_o.toc());
        lk_ms = t_o.toc();
        //printf("track cnt %d\n", (int)ids.size());
    }

    for (auto &n : track_cnt)
        n++;

    if (1)
    {
        //rejectWithF();
        ROS_DEBUG("set mask begins");
        TicToc t_m;
        setMask();
        ROS_DEBUG("set mask costs %fms", t_m.toc());

        ROS_DEBUG("detect feature begins");
        TicToc t_t;
        tracked_cnt = static_cast<int>(cur_pts.size());
        lost_cnt = static_cast<int>(prev_pts.size()) - tracked_cnt;
        int n_max_cnt = MAX_CNT - static_cast<int>(cur_pts.size());
        if (n_max_cnt > 0)
        {
            if(mask.empty())
                cout << "mask is empty " << endl;
            if (mask.type() != CV_8UC1)
                cout << "mask type wrong " << endl;
            // 检测降采样（DETECT_SCALE<1.0，默认1.0=全分辨率原行为）：
            // 在缩小图上跑 goodFeaturesToTrack（面积1/s²，耗时近似1/s²），
            // 角点坐标放大回全图。角点初值精度要求低（LK 随后收敛到亚像素）。
            // 掩码随图等比缩放，保持全图分布密度一致。
            if (DETECT_SCALE < 1.0 && DETECT_SCALE > 0.0)
            {
                cv::Mat det_img_ds, mask_ds;
                cv::resize(cur_detect_img, det_img_ds, cv::Size(), DETECT_SCALE, DETECT_SCALE, cv::INTER_AREA);
                cv::resize(mask, mask_ds, cv::Size(), DETECT_SCALE, DETECT_SCALE, cv::INTER_NEAREST);
                cv::goodFeaturesToTrack(det_img_ds, n_pts, n_max_cnt, 0.01, MIN_DIST * TRACK_SCALE * DETECT_SCALE, mask_ds);
                for (auto &p : n_pts)
                {
                    p.x = p.x / DETECT_SCALE / TRACK_SCALE;
                    p.y = p.y / DETECT_SCALE / TRACK_SCALE;
                }
            }
            else
            {
                cv::goodFeaturesToTrack(cur_detect_img, n_pts, n_max_cnt, 0.01, MIN_DIST * TRACK_SCALE, mask);
                for (auto &p : n_pts)
                {
                    p.x /= TRACK_SCALE;
                    p.y /= TRACK_SCALE;
                }
            }
        }
        else
            n_pts.clear();
        ROS_DEBUG("detect feature costs: %f ms", t_t.toc());
        detect_ms = t_t.toc();

        for (auto &p : n_pts)
        {
            cur_pts.push_back(p);
            ids.push_back(n_id++);
            track_cnt.push_back(1);
        }
        new_cnt = static_cast<int>(n_pts.size());
        //printf("feature cnt after add %d\n", (int)ids.size());
    }

    cur_un_pts = undistortedPts(cur_pts, m_camera[0]);
    pts_velocity = ptsVelocity(ids, cur_un_pts, cur_un_pts_map, prev_un_pts_map);

    if(!_img1.empty() && stereo_cam)
    {
        ids_right.clear();
        cur_right_pts.clear();
        cur_un_right_pts.clear();
        right_pts_velocity.clear();
        cur_un_right_pts_map.clear();
        if(!cur_pts.empty())
        {
            //printf("stereo image; track feature on right image\n");
            vector<cv::Point2f> reverseLeftPts;
            vector<uchar> status, statusRightLeft;
            vector<float> err;
            // cur left ---- cur right
            cv::calcOpticalFlowPyrLK(cur_img, rightImg, cur_pts, cur_right_pts, status, err, cv::Size(21, 21), 3);
            // reverse check cur right ---- cur left
            if(FLOW_BACK)
            {
                cv::calcOpticalFlowPyrLK(rightImg, cur_img, cur_right_pts, reverseLeftPts, statusRightLeft, err, cv::Size(21, 21), 3);
                for(size_t i = 0; i < status.size(); i++)
                {
                    if(status[i] && statusRightLeft[i] && inBorder(cur_right_pts[i]) && distance(cur_pts[i], reverseLeftPts[i]) <= 0.5)
                        status[i] = 1;
                    else
                        status[i] = 0;
                }
            }

            ids_right = ids;
            reduceVector(cur_right_pts, status);
            reduceVector(ids_right, status);
            // only keep left-right pts
            /*
            reduceVector(cur_pts, status);
            reduceVector(ids, status);
            reduceVector(track_cnt, status);
            reduceVector(cur_un_pts, status);
            reduceVector(pts_velocity, status);
            */
            cur_un_right_pts = undistortedPts(cur_right_pts, m_camera[1]);
            right_pts_velocity = ptsVelocity(ids_right, cur_un_right_pts, cur_un_right_pts_map, prev_un_right_pts_map);
        }
        prev_un_right_pts_map = cur_un_right_pts_map;
    }
    if(SHOW_TRACK)
        drawTrack(cur_img, rightImg, ids, cur_pts, cur_right_pts, prevLeftPtsMap);

    prev_img = cur_img;
    prev_work_img = cur_work_img.clone();
    prev_track_img = cur_track_img.clone();
    prev_pts = cur_pts;
    prev_un_pts = cur_un_pts;
    prev_un_pts_map = cur_un_pts_map;
    prev_time = cur_time;
    hasPrediction = false;

    prevLeftPtsMap.clear();
    for(size_t i = 0; i < cur_pts.size(); i++)
        prevLeftPtsMap[ids[i]] = cur_pts[i];

    map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> featureFrame;
    for (size_t i = 0; i < ids.size(); i++)
    {
        int feature_id = ids[i];
        double x, y ,z;
        x = cur_un_pts[i].x;
        y = cur_un_pts[i].y;
        z = 1;
        double p_u, p_v;
        p_u = cur_pts[i].x;
        p_v = cur_pts[i].y;
        int camera_id = 0;
        double velocity_x, velocity_y;
        velocity_x = pts_velocity[i].x;
        velocity_y = pts_velocity[i].y;

        Eigen::Matrix<double, 7, 1> xyz_uv_velocity;
        xyz_uv_velocity << x, y, z, p_u, p_v, velocity_x, velocity_y;
        featureFrame[feature_id].emplace_back(camera_id,  xyz_uv_velocity);
    }

    if (!_img1.empty() && stereo_cam)
    {
        for (size_t i = 0; i < ids_right.size(); i++)
        {
            int feature_id = ids_right[i];
            double x, y ,z;
            x = cur_un_right_pts[i].x;
            y = cur_un_right_pts[i].y;
            z = 1;
            double p_u, p_v;
            p_u = cur_right_pts[i].x;
            p_v = cur_right_pts[i].y;
            int camera_id = 1;
            double velocity_x, velocity_y;
            velocity_x = right_pts_velocity[i].x;
            velocity_y = right_pts_velocity[i].y;

            Eigen::Matrix<double, 7, 1> xyz_uv_velocity;
            xyz_uv_velocity << x, y, z, p_u, p_v, velocity_x, velocity_y;
            featureFrame[feature_id].emplace_back(camera_id,  xyz_uv_velocity);
        }
    }

    //printf("feature track whole time %f\n", t_r.toc());
    if (mean_flow_n > 0)
        mean_flow_px /= mean_flow_n;
    DebugLogger::instance().logTracker(cur_time, static_cast<int>(ids.size()), tracked_cnt, new_cnt,
                                       lost_cnt, preprocess_ms, lk_ms, detect_ms, mean_flow_px,
                                       cold_start_cnt, reverse_reject,
                                       rev_rej_dist_avg, rev_rej_dist_median, rev_rej_frac_near,
                                       h_inliers, h_sub_cnt, h_reproj_ms, orb_ms, orb_recover_cnt);
    return featureFrame;
}

void FeatureTracker::rejectWithF()
{
    if (cur_pts.size() >= 8)
    {
        ROS_DEBUG("FM ransac begins");
        TicToc t_f;
        vector<cv::Point2f> un_cur_pts(cur_pts.size()), un_prev_pts(prev_pts.size());
        for (unsigned int i = 0; i < cur_pts.size(); i++)
        {
            Eigen::Vector3d tmp_p;
            m_camera[0]->liftProjective(Eigen::Vector2d(cur_pts[i].x, cur_pts[i].y), tmp_p);
            tmp_p.x() = FOCAL_LENGTH * tmp_p.x() / tmp_p.z() + col / 2.0;
            tmp_p.y() = FOCAL_LENGTH * tmp_p.y() / tmp_p.z() + row / 2.0;
            un_cur_pts[i] = cv::Point2f(tmp_p.x(), tmp_p.y());

            m_camera[0]->liftProjective(Eigen::Vector2d(prev_pts[i].x, prev_pts[i].y), tmp_p);
            tmp_p.x() = FOCAL_LENGTH * tmp_p.x() / tmp_p.z() + col / 2.0;
            tmp_p.y() = FOCAL_LENGTH * tmp_p.y() / tmp_p.z() + row / 2.0;
            un_prev_pts[i] = cv::Point2f(tmp_p.x(), tmp_p.y());
        }

        vector<uchar> status;
        cv::findFundamentalMat(un_cur_pts, un_prev_pts, cv::FM_RANSAC, F_THRESHOLD, 0.99, status);
        int size_a = cur_pts.size();
        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(cur_un_pts, status);
        reduceVector(ids, status);
        reduceVector(track_cnt, status);
        ROS_DEBUG("FM ransac: %d -> %lu: %f", size_a, cur_pts.size(), 1.0 * cur_pts.size() / size_a);
        ROS_DEBUG("FM ransac costs: %fms", t_f.toc());
    }
}

void FeatureTracker::readIntrinsicParameter(const vector<string> &calib_file)
{
    for (size_t i = 0; i < calib_file.size(); i++)
    {
        ROS_INFO("reading paramerter of camera %s", calib_file[i].c_str());
        camodocal::CameraPtr camera = CameraFactory::instance()->generateCameraFromYamlFile(calib_file[i]);
        m_camera.push_back(camera);
    }
    if (calib_file.size() == 2)
        stereo_cam = 1;
}

void FeatureTracker::showUndistortion(const string &name)
{
    cv::Mat undistortedImg(row + 600, col + 600, CV_8UC1, cv::Scalar(0));
    vector<Eigen::Vector2d> distortedp, undistortedp;
    for (int i = 0; i < col; i++)
        for (int j = 0; j < row; j++)
        {
            Eigen::Vector2d a(i, j);
            Eigen::Vector3d b;
            m_camera[0]->liftProjective(a, b);
            distortedp.push_back(a);
            undistortedp.push_back(Eigen::Vector2d(b.x() / b.z(), b.y() / b.z()));
            //printf("%f,%f->%f,%f,%f\n)\n", a.x(), a.y(), b.x(), b.y(), b.z());
        }
    for (int i = 0; i < int(undistortedp.size()); i++)
    {
        cv::Mat pp(3, 1, CV_32FC1);
        pp.at<float>(0, 0) = undistortedp[i].x() * FOCAL_LENGTH + col / 2;
        pp.at<float>(1, 0) = undistortedp[i].y() * FOCAL_LENGTH + row / 2;
        pp.at<float>(2, 0) = 1.0;
        //cout << trackerData[0].K << endl;
        //printf("%lf %lf\n", p.at<float>(1, 0), p.at<float>(0, 0));
        //printf("%lf %lf\n", pp.at<float>(1, 0), pp.at<float>(0, 0));
        if (pp.at<float>(1, 0) + 300 >= 0 && pp.at<float>(1, 0) + 300 < row + 600 && pp.at<float>(0, 0) + 300 >= 0 && pp.at<float>(0, 0) + 300 < col + 600)
        {
            undistortedImg.at<uchar>(pp.at<float>(1, 0) + 300, pp.at<float>(0, 0) + 300) = cur_img.at<uchar>(distortedp[i].y(), distortedp[i].x());
        }
        else
        {
            //ROS_ERROR("(%f %f) -> (%f %f)", distortedp[i].y, distortedp[i].x, pp.at<float>(1, 0), pp.at<float>(0, 0));
        }
    }
    // turn the following code on if you need
    // cv::imshow(name, undistortedImg);
    // cv::waitKey(0);
}

vector<cv::Point2f> FeatureTracker::undistortedPts(vector<cv::Point2f> &pts, camodocal::CameraPtr cam)
{
    vector<cv::Point2f> un_pts;
    for (unsigned int i = 0; i < pts.size(); i++)
    {
        Eigen::Vector2d a(pts[i].x, pts[i].y);
        Eigen::Vector3d b;
        cam->liftProjective(a, b);
        un_pts.push_back(cv::Point2f(b.x() / b.z(), b.y() / b.z()));
    }
    return un_pts;
}

vector<cv::Point2f> FeatureTracker::ptsVelocity(vector<int> &ids, vector<cv::Point2f> &pts, 
                                            map<int, cv::Point2f> &cur_id_pts, map<int, cv::Point2f> &prev_id_pts)
{
    vector<cv::Point2f> pts_velocity;
    cur_id_pts.clear();
    for (unsigned int i = 0; i < ids.size(); i++)
    {
        cur_id_pts.insert(make_pair(ids[i], pts[i]));
    }

    // caculate points velocity
    if (!prev_id_pts.empty())
    {
        double dt = cur_time - prev_time;
        
        for (unsigned int i = 0; i < pts.size(); i++)
        {
            std::map<int, cv::Point2f>::iterator it;
            it = prev_id_pts.find(ids[i]);
            if (it != prev_id_pts.end())
            {
                double v_x = (pts[i].x - it->second.x) / dt;
                double v_y = (pts[i].y - it->second.y) / dt;
                pts_velocity.push_back(cv::Point2f(v_x, v_y));
            }
            else
                pts_velocity.push_back(cv::Point2f(0, 0));

        }
    }
    else
    {
        for (unsigned int i = 0; i < cur_pts.size(); i++)
        {
            pts_velocity.push_back(cv::Point2f(0, 0));
        }
    }
    return pts_velocity;
}

void FeatureTracker::drawTrack(const cv::Mat &imLeft, const cv::Mat &imRight, 
                               vector<int> &curLeftIds,
                               vector<cv::Point2f> &curLeftPts, 
                               vector<cv::Point2f> &curRightPts,
                               map<int, cv::Point2f> &prevLeftPtsMap)
{
    //int rows = imLeft.rows;
    int cols = imLeft.cols;
    if (!imRight.empty() && stereo_cam)
        cv::hconcat(imLeft, imRight, imTrack);
    else
        imTrack = imLeft.clone();
    cv::cvtColor(imTrack, imTrack, cv::COLOR_GRAY2RGB);

    for (size_t j = 0; j < curLeftPts.size(); j++)
    {
        double len = std::min(1.0, 1.0 * track_cnt[j] / 20);
        cv::circle(imTrack, curLeftPts[j], 2, cv::Scalar(255 * (1 - len), 0, 255 * len), 2);
    }
    if (!imRight.empty() && stereo_cam)
    {
        for (size_t i = 0; i < curRightPts.size(); i++)
        {
            cv::Point2f rightPt = curRightPts[i];
            rightPt.x += cols;
            cv::circle(imTrack, rightPt, 2, cv::Scalar(0, 255, 0), 2);
            //cv::Point2f leftPt = curLeftPtsTrackRight[i];
            //cv::line(imTrack, leftPt, rightPt, cv::Scalar(0, 255, 0), 1, 8, 0);
        }
    }
    
    map<int, cv::Point2f>::iterator mapIt;
    for (size_t i = 0; i < curLeftIds.size(); i++)
    {
        int id = curLeftIds[i];
        mapIt = prevLeftPtsMap.find(id);
        if(mapIt != prevLeftPtsMap.end())
        {
            cv::arrowedLine(imTrack, curLeftPts[i], mapIt->second, cv::Scalar(0, 255, 0), 1, 8, 0, 0.2);
        }
    }

    //draw prediction
    /*
    for(size_t i = 0; i < predict_pts_debug.size(); i++)
    {
        cv::circle(imTrack, predict_pts_debug[i], 2, cv::Scalar(0, 170, 255), 2);
    }
    */
    //printf("predict pts size %d \n", (int)predict_pts_debug.size());

    //cv::Mat imCur2Compress;
    //cv::resize(imCur2, imCur2Compress, cv::Size(cols, rows / 2));
}


void FeatureTracker::setPrediction(map<int, Eigen::Vector3d> &predictPts)
{
    hasPrediction = true;
    predict_pts.clear();
    predict_pts_debug.clear();
    map<int, Eigen::Vector3d>::iterator itPredict;
    for (size_t i = 0; i < ids.size(); i++)
    {
        //printf("prevLeftId size %d prevLeftPts size %d\n",(int)prevLeftIds.size(), (int)prevLeftPts.size());
        int id = ids[i];
        itPredict = predictPts.find(id);
        if (itPredict != predictPts.end())
        {
            Eigen::Vector2d tmp_uv;
            m_camera[0]->spaceToPlane(itPredict->second, tmp_uv);
            predict_pts.push_back(cv::Point2f(tmp_uv.x(), tmp_uv.y()));
            predict_pts_debug.push_back(cv::Point2f(tmp_uv.x(), tmp_uv.y()));
        }
        else
            predict_pts.push_back(prev_pts[i]);
    }
}


void FeatureTracker::removeOutliers(set<int> &removePtsIds)
{
    std::set<int>::iterator itSet;
    vector<uchar> status;
    for (size_t i = 0; i < ids.size(); i++)
    {
        itSet = removePtsIds.find(ids[i]);
        if(itSet != removePtsIds.end())
            status.push_back(0);
        else
            status.push_back(1);
    }

    reduceVector(prev_pts, status);
    reduceVector(ids, status);
    reduceVector(track_cnt, status);
}


cv::Mat FeatureTracker::getTrackImage()
{
    return imTrack;
}
