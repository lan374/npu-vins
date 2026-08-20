/*******************************************************
 * GPS 位置先验因子 (紧耦合): 只约束滑窗帧的平移部分
 * residual = (P_i - gps_pos) / sigma, 3 自由度
 * 用于将 GPS 绝对位置先验直接加入 VIO 滑窗优化
 *******************************************************/

#pragma once

#include <ceres/ceres.h>
#include <Eigen/Dense>

class GPSPositionFactor : public ceres::SizedCostFunction<3, 7>
{
public:
    GPSPositionFactor(const Eigen::Vector3d &_gps_pos, double _sigma)
    {
        gps_pos = _gps_pos;
        sigma = _sigma;
        if (sigma < 1e-6)
            sigma = 1e-6;
    }

    virtual bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const
    {
        Eigen::Vector3d P(parameters[0][0], parameters[0][1], parameters[0][2]);
        Eigen::Map<Eigen::Vector3d> residual(residuals);
        residual = (P - gps_pos) / sigma;

        if (jacobians)
        {
            if (jacobians[0])
            {
                Eigen::Map<Eigen::Matrix<double, 3, 7, Eigen::RowMajor>> jacobian_pose(jacobians[0]);
                jacobian_pose.setZero();
                jacobian_pose.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() / sigma;
            }
        }
        return true;
    }

    Eigen::Vector3d gps_pos;
    double sigma;
};