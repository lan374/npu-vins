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

#include "initial_alignment.h"

void solveGyroscopeBias(map<double, ImageFrame> &all_image_frame, Vector3d* Bgs)
{
    Matrix3d A;
    Vector3d b;
    Vector3d delta_bg;
    A.setZero();
    b.setZero();
    map<double, ImageFrame>::iterator frame_i;
    map<double, ImageFrame>::iterator frame_j;
    for (frame_i = all_image_frame.begin(); next(frame_i) != all_image_frame.end(); frame_i++)
    {
        frame_j = next(frame_i);
        MatrixXd tmp_A(3, 3);
        tmp_A.setZero();
        VectorXd tmp_b(3);
        tmp_b.setZero();
        Eigen::Quaterniond q_ij(frame_i->second.R.transpose() * frame_j->second.R);
        tmp_A = frame_j->second.pre_integration->jacobian.template block<3, 3>(O_R, O_BG);
        tmp_b = 2 * (frame_j->second.pre_integration->delta_q.inverse() * q_ij).vec();
        A += tmp_A.transpose() * tmp_A;
        b += tmp_A.transpose() * tmp_b;
    }
    delta_bg = A.ldlt().solve(b);
    ROS_WARN_STREAM("gyroscope bias initial calibration " << delta_bg.transpose());

    for (int i = 0; i <= WINDOW_SIZE; i++)
        Bgs[i] += delta_bg;

    for (frame_i = all_image_frame.begin(); next(frame_i) != all_image_frame.end( ); frame_i++)
    {
        frame_j = next(frame_i);
        frame_j->second.pre_integration->repropagate(Vector3d::Zero(), Bgs[0]);
    }
}


MatrixXd TangentBasis(Vector3d &g0)
{
    Vector3d b, c;
    Vector3d a = g0.normalized();
    Vector3d tmp(0, 0, 1);
    if(a == tmp)
        tmp << 1, 0, 0;
    b = (tmp - a * (a.transpose() * tmp)).normalized();
    c = a.cross(b);
    MatrixXd bc(3, 2);
    bc.block<3, 1>(0, 0) = b;
    bc.block<3, 1>(0, 1) = c;
    return bc;
}

void RefineGravity(map<double, ImageFrame> &all_image_frame, Vector3d &g, VectorXd &x)
{
    Vector3d g0 = g.normalized() * G.norm();
    Vector3d lx, ly;
    //VectorXd x;
    int all_frame_count = all_image_frame.size();
    int n_state = all_frame_count * 3 + 2 + 1;

    MatrixXd A{n_state, n_state};
    A.setZero();
    VectorXd b{n_state};
    b.setZero();

    map<double, ImageFrame>::iterator frame_i;
    map<double, ImageFrame>::iterator frame_j;
    for(int k = 0; k < 4; k++)
    {
        MatrixXd lxly(3, 2);
        lxly = TangentBasis(g0);
        int i = 0;
        for (frame_i = all_image_frame.begin(); next(frame_i) != all_image_frame.end(); frame_i++, i++)
        {
            frame_j = next(frame_i);

            MatrixXd tmp_A(6, 9);
            tmp_A.setZero();
            VectorXd tmp_b(6);
            tmp_b.setZero();

            double dt = frame_j->second.pre_integration->sum_dt;


            tmp_A.block<3, 3>(0, 0) = -dt * Matrix3d::Identity();
            tmp_A.block<3, 2>(0, 6) = frame_i->second.R.transpose() * dt * dt / 2 * Matrix3d::Identity() * lxly;
            tmp_A.block<3, 1>(0, 8) = frame_i->second.R.transpose() * (frame_j->second.T - frame_i->second.T) / 100.0;     
            tmp_b.block<3, 1>(0, 0) = frame_j->second.pre_integration->delta_p + frame_i->second.R.transpose() * frame_j->second.R * TIC[0] - TIC[0] - frame_i->second.R.transpose() * dt * dt / 2 * g0;

            tmp_A.block<3, 3>(3, 0) = -Matrix3d::Identity();
            tmp_A.block<3, 3>(3, 3) = frame_i->second.R.transpose() * frame_j->second.R;
            tmp_A.block<3, 2>(3, 6) = frame_i->second.R.transpose() * dt * Matrix3d::Identity() * lxly;
            tmp_b.block<3, 1>(3, 0) = frame_j->second.pre_integration->delta_v - frame_i->second.R.transpose() * dt * Matrix3d::Identity() * g0;


            Matrix<double, 6, 6> cov_inv = Matrix<double, 6, 6>::Zero();
            //cov.block<6, 6>(0, 0) = IMU_cov[i + 1];
            //MatrixXd cov_inv = cov.inverse();
            cov_inv.setIdentity();

            MatrixXd r_A = tmp_A.transpose() * cov_inv * tmp_A;
            VectorXd r_b = tmp_A.transpose() * cov_inv * tmp_b;

            A.block<6, 6>(i * 3, i * 3) += r_A.topLeftCorner<6, 6>();
            b.segment<6>(i * 3) += r_b.head<6>();

            A.bottomRightCorner<3, 3>() += r_A.bottomRightCorner<3, 3>();
            b.tail<3>() += r_b.tail<3>();

            A.block<6, 3>(i * 3, n_state - 3) += r_A.topRightCorner<6, 3>();
            A.block<3, 6>(n_state - 3, i * 3) += r_A.bottomLeftCorner<3, 6>();
        }
            A = A * 1000.0;
            b = b * 1000.0;
            x = A.ldlt().solve(b);
            VectorXd dg = x.segment<2>(n_state - 3);
            g0 = (g0 + lxly * dg).normalized() * G.norm();
            //double s = x(n_state - 1);
    }   
    g = g0;
}

bool LinearAlignment(map<double, ImageFrame> &all_image_frame, Vector3d &g, VectorXd &x)
{
    int all_frame_count = all_image_frame.size();
    int n_state = all_frame_count * 3 + 3 + 1;

    MatrixXd A{n_state, n_state};
    A.setZero();
    VectorXd b{n_state};
    b.setZero();

    map<double, ImageFrame>::iterator frame_i;
    map<double, ImageFrame>::iterator frame_j;
    int i = 0;
    for (frame_i = all_image_frame.begin(); next(frame_i) != all_image_frame.end(); frame_i++, i++)
    {
        frame_j = next(frame_i);

        MatrixXd tmp_A(6, 10);
        tmp_A.setZero();
        VectorXd tmp_b(6);
        tmp_b.setZero();

        double dt = frame_j->second.pre_integration->sum_dt;

        tmp_A.block<3, 3>(0, 0) = -dt * Matrix3d::Identity();
        tmp_A.block<3, 3>(0, 6) = frame_i->second.R.transpose() * dt * dt / 2 * Matrix3d::Identity();
        tmp_A.block<3, 1>(0, 9) = frame_i->second.R.transpose() * (frame_j->second.T - frame_i->second.T) / 100.0;     
        tmp_b.block<3, 1>(0, 0) = frame_j->second.pre_integration->delta_p + frame_i->second.R.transpose() * frame_j->second.R * TIC[0] - TIC[0];
        //cout << "delta_p   " << frame_j->second.pre_integration->delta_p.transpose() << endl;
        tmp_A.block<3, 3>(3, 0) = -Matrix3d::Identity();
        tmp_A.block<3, 3>(3, 3) = frame_i->second.R.transpose() * frame_j->second.R;
        tmp_A.block<3, 3>(3, 6) = frame_i->second.R.transpose() * dt * Matrix3d::Identity();
        tmp_b.block<3, 1>(3, 0) = frame_j->second.pre_integration->delta_v;
        //cout << "delta_v   " << frame_j->second.pre_integration->delta_v.transpose() << endl;

        Matrix<double, 6, 6> cov_inv = Matrix<double, 6, 6>::Zero();
        //cov.block<6, 6>(0, 0) = IMU_cov[i + 1];
        //MatrixXd cov_inv = cov.inverse();
        cov_inv.setIdentity();

        MatrixXd r_A = tmp_A.transpose() * cov_inv * tmp_A;
        VectorXd r_b = tmp_A.transpose() * cov_inv * tmp_b;

        A.block<6, 6>(i * 3, i * 3) += r_A.topLeftCorner<6, 6>();
        b.segment<6>(i * 3) += r_b.head<6>();

        A.bottomRightCorner<4, 4>() += r_A.bottomRightCorner<4, 4>();
        b.tail<4>() += r_b.tail<4>();

        A.block<6, 4>(i * 3, n_state - 4) += r_A.topRightCorner<6, 4>();
        A.block<4, 6>(n_state - 4, i * 3) += r_A.bottomLeftCorner<4, 6>();
    }
    A = A * 1000.0;
    b = b * 1000.0;
    if (INIT_VEL_SMOOTH > 0.0)
    {
        // 打破匀速飞行时 尺度<->速度 退化: 对相邻帧速度差加先验 (v_{i+1} - v_i) 趋向 0
        for (int i = 0; i < all_frame_count - 1; i++)
        {
            A.block<3, 3>(i * 3, i * 3) += INIT_VEL_SMOOTH * Matrix3d::Identity();
            A.block<3, 3>(i * 3, (i + 1) * 3) -= INIT_VEL_SMOOTH * Matrix3d::Identity();
            A.block<3, 3>((i + 1) * 3, i * 3) -= INIT_VEL_SMOOTH * Matrix3d::Identity();
            A.block<3, 3>((i + 1) * 3, (i + 1) * 3) += INIT_VEL_SMOOTH * Matrix3d::Identity();
        }
    }
    x = A.ldlt().solve(b);
    double s = x(n_state - 1) / 100.0;
    Vector3d g_lin = x.segment<3>(n_state - 4);
    {
        // 全局轨迹拟合尺度估计: s*V_k = v0*t_k + Q_k,  V_k=视觉位移(相对帧0), Q_k=IMU加速度双重积分
        // 利用长缓冲内轨迹的弯曲(转弯)使尺度可观测, 同时 v0 作为自由参数
        double s_glob = -1.0;
        {
            MatrixXd A_fit(all_frame_count * 3, 4);
            VectorXd b_fit(all_frame_count * 3);
            A_fit.setZero();
            b_fit.setZero();
            int idx = 0;
            Vector3d p_vis0 = all_image_frame.begin()->second.T;
            double t0 = all_image_frame.begin()->first;
            Vector3d v_w(0, 0, 0);
            Vector3d D(0, 0, 0);
            for (map<double, ImageFrame>::iterator a = all_image_frame.begin(); a != all_image_frame.end(); a++)
            {
                double t = a->first;
                Vector3d V = a->second.T - p_vis0;
                A_fit.block<3, 1>(idx * 3, 0) = V;
                A_fit.block<3, 3>(idx * 3, 1) = -(t - t0) * Matrix3d::Identity();
                b_fit.segment<3>(idx * 3) = D;
                idx++;
                map<double, ImageFrame>::iterator an = next(a);
                if (an != all_image_frame.end())
                {
                    double dt = an->second.pre_integration->sum_dt;
                    Vector3d acc_w = (a->second.R * an->second.pre_integration->delta_v - g_lin * dt) / dt;
                    v_w += acc_w * dt;
                    D += v_w * dt;
                }
            }
            MatrixXd AtA = A_fit.transpose() * A_fit;
            VectorXd Atb = A_fit.transpose() * b_fit;
            VectorXd x_fit = AtA.ldlt().solve(Atb);
            s_glob = x_fit(0);
            Vector3d v0_est = x_fit.segment<3>(1);
            ROS_WARN("global trajectory fit: s_glob=%.4f v0=(%.2f %.2f %.2f) n=%d (vs linear s=%.4f)",
                     s_glob, v0_est(0), v0_est(1), v0_est(2), all_frame_count, s);
            {
                // 诊断: 体坐标系下 视觉位移方向 vs IMU delta_v 方向 (应为同向, 差正比例因子)
                double cos_sum = 0.0;
                int nd = 0;
                for (map<double, ImageFrame>::iterator a = all_image_frame.begin(); next(a) != all_image_frame.end() && nd < 12; a++)
                {
                    map<double, ImageFrame>::iterator b2 = next(a);
                    Vector3d vis_delta_body = a->second.R.transpose() * (b2->second.T - a->second.T);
                    Vector3d imu_dv = b2->second.pre_integration->delta_v;
                    if (vis_delta_body.norm() > 1e-4 && imu_dv.norm() > 1e-4)
                    {
                        cos_sum += vis_delta_body.normalized().dot(imu_dv.normalized());
                        nd++;
                    }
                }
                ROS_WARN("  body-frame dir: mean cos(vis_delta, imu_dv)=%.3f over %d pairs", cos_sum/max(nd,1), nd);
            }
        }
        if (s_glob > 0.0 && fabs(g_lin.norm() - G.norm()) < 0.5)
            s = s_glob;
    }
    ROS_WARN("LinearAlignment: n_state=%d s=%.6f frames=%d", n_state, s, (int)all_image_frame.size());
    Eigen::JacobiSVD<MatrixXd> svd_A(A);
    double sv_max = svd_A.singularValues()(0);
    double sv_scale = svd_A.singularValues()(n_state - 1);
    if (INIT_MIN_SCALE_COND > 0.0 && sv_scale < INIT_MIN_SCALE_COND * sv_max)
    {
        ROS_WARN("LinearAlignment REJECT: scale direction ill-conditioned (sv_scale=%.3e sv_max=%.3e ratio=%.2e < %.2e)",
                 sv_scale, sv_max, sv_scale / sv_max, INIT_MIN_SCALE_COND);
        return false;
    }
    g = x.segment<3>(n_state - 4);
    ROS_WARN_STREAM(" result g  norm=" << g.norm() << " g=" << g.transpose());
    if (fabs(g.norm() - G.norm()) > 0.5 || s < 0)
    {
        ROS_WARN("LinearAlignment FAIL: |g|-G=%.3f s=%.6f", fabs(g.norm()-G.norm()), s);
        return false;
    }

    RefineGravity(all_image_frame, g, x);
    s = (x.tail<1>())(0) / 100.0;
    (x.tail<1>())(0) = s;
    ROS_DEBUG_STREAM(" refine     " << g.norm() << " " << g.transpose());
    if(s < 0.0 )
        return false;   
    else
        return true;
}

bool VisualIMUAlignment(map<double, ImageFrame> &all_image_frame, Vector3d* Bgs, Vector3d &g, VectorXd &x)
{
    solveGyroscopeBias(all_image_frame, Bgs);

    if(LinearAlignment(all_image_frame, g, x))
        return true;
    else 
        return false;
}
