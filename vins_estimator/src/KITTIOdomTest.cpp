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

#include <iostream>
#include <stdio.h>
#include <opencv2/opencv.hpp>
#include <cmath>
#include <string>
#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <cv_bridge/cv_bridge.h>
#include "estimator/estimator.h"
#include "utility/visualization.h"
#include "utility/debug_logger.h"

using namespace std;
using namespace Eigen;

Estimator estimator;

Eigen::Matrix3d c1Rc0, c0Rc1;
Eigen::Vector3d c1Tc0, c0Tc1;

// history for relative-motion error computation
vector<Matrix4d> est_poses_;
vector<Matrix4d> gt_prev_;

// load KITTI ground-truth poses (3x4 per line, from <root>/poses/XX.txt)
static bool loadGtPoses(const string &dataPath, vector<Matrix4d> &gt)
{
    string seqDir = dataPath;
    while(!seqDir.empty() && seqDir.back() == '/') seqDir.pop_back();
    size_t slash = seqDir.find_last_of('/');
    string seqName = seqDir.substr(slash + 1);
    string root = seqDir.substr(0, slash);
    slash = root.find_last_of('/');
    if(slash != string::npos) root = root.substr(0, slash);
    string posePath = root + "/poses/" + seqName + ".txt";
    FILE* file = std::fopen(posePath.c_str(), "r");
    if(file == NULL)
    {
        printf("cannot find GT pose file: %s\n", posePath.c_str());
        return false;
    }
    double vals[12];
    while(fscanf(file, "%lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf",
                 &vals[0],&vals[1],&vals[2],&vals[3],&vals[4],&vals[5],
                 &vals[6],&vals[7],&vals[8],&vals[9],&vals[10],&vals[11]) == 12)
    {
        Matrix4d T;
        T << vals[0], vals[1], vals[2], vals[3],
             vals[4], vals[5], vals[6], vals[7],
             vals[8], vals[9], vals[10], vals[11],
             0, 0, 0, 1;
        gt.push_back(T);
    }
    std::fclose(file);
    printf("loaded %lu GT poses from %s\n", gt.size(), posePath.c_str());
    return true;
}

int main(int argc, char** argv)
{
	ros::init(argc, argv, "vins_estimator");
	ros::NodeHandle n("~");
	ros::console::set_logger_level(ROSCONSOLE_DEFAULT_NAME, ros::console::levels::Info);

	// 固定 OpenCV RANSAC 随机种子
	cv::RNG &rng = cv::theRNG();
	rng.state = 42;
	for (int i = 0; i < argc; i++)
	{
		std::string a = argv[i];
		if (a.rfind("seed=", 0) == 0)
			rng.state = (uint64_t)std::stoul(a.substr(5));
	}

	ros::Publisher pubLeftImage = n.advertise<sensor_msgs::Image>("/leftImage",1000);
	ros::Publisher pubRightImage = n.advertise<sensor_msgs::Image>("/rightImage",1000);

	if(argc < 3)
	{
		printf("please intput: rosrun vins kitti_odom_test [config file] [data folder] \n"
			   "for example: rosrun vins kitti_odom_test "
			   "~/catkin_ws/src/VINS-Fusion/config/kitti_odom/kitti_config00-02.yaml "
			   "/media/tony-ws1/disk_D/kitti/odometry/sequences/00/ \n");
		return 1;
	}

	string config_file = argv[1];
	string sequence = argv[2];
	string gps_file = "";
	for (int i = 1; i < argc; i++)
	{
		string a = argv[i];
		if (a.rfind("seed=", 0) == 0)
			continue;
		if (i == 1)
			config_file = a;
		else if (i == 2)
			sequence = a;
		else
			gps_file = a;
	}
	printf("config_file: %s\n", config_file.c_str());
	printf("read sequence: %s\n", sequence.c_str());
	if (!gps_file.empty())
		printf("gps file: %s\n", gps_file.c_str());
	string dataPath = sequence + "/";

	readParameters(config_file);
	estimator.setParameter();
	registerPub(n);

	// 加载 GPS (可选): 格式 t x y z sigma (KITTI 世界系)
	if (!gps_file.empty())
	{
		FILE* gf = std::fopen(gps_file.c_str(), "r");
		if (gf == NULL)
		{
			printf("cannot open gps file %s\n", gps_file.c_str());
			return 1;
		}
		double t, x, y, z, sigma;
		int cnt = 0;
		while (fscanf(gf, "%lf %lf %lf %lf %lf", &t, &x, &y, &z, &sigma) == 5)
		{
			estimator.inputGPS(t, Vector3d(x, y, z), sigma);
			cnt++;
		}
		std::fclose(gf);
		printf("loaded %d GPS msgs\n", cnt);
	}

	vector<Matrix4d> gtPoses;
	bool hasGt = loadGtPoses(dataPath, gtPoses);

	// load image list
	FILE* file;
	file = std::fopen((dataPath + "times.txt").c_str() , "r");
	if(file == NULL){
	    printf("cannot find file: %stimes.txt\n", dataPath.c_str());
	    ROS_BREAK();
	    return 0;          
	}
	double imageTime;
	vector<double> imageTimeList;
	while ( fscanf(file, "%lf", &imageTime) != EOF)
	{
	    imageTimeList.push_back(imageTime);
	}
	std::fclose(file);

	string leftImagePath, rightImagePath;
	cv::Mat imLeft, imRight;
	FILE* outFile;
	outFile = fopen((OUTPUT_FOLDER + "/vio.txt").c_str(),"w");
	if(outFile == NULL)
		printf("Output path dosen't exist: %s\n", OUTPUT_FOLDER.c_str());

	for (size_t i = 0; i < imageTimeList.size(); i++)
	{	
		if(ros::ok())
		{
			printf("\nprocess image %d\n", (int)i);
			stringstream ss;
			ss << setfill('0') << setw(6) << i;
			leftImagePath = dataPath + "image_0/" + ss.str() + ".png";
			rightImagePath = dataPath + "image_1/" + ss.str() + ".png";
			//printf("%lu  %f \n", i, imageTimeList[i]);
			//printf("%s\n", leftImagePath.c_str() );
			//printf("%s\n", rightImagePath.c_str() );

			imLeft = cv::imread(leftImagePath, cv::IMREAD_GRAYSCALE );
			sensor_msgs::ImagePtr imLeftMsg = cv_bridge::CvImage(std_msgs::Header(), "mono8", imLeft).toImageMsg();
			imLeftMsg->header.stamp = ros::Time(imageTimeList[i]);
			pubLeftImage.publish(imLeftMsg);

			imRight = cv::imread(rightImagePath, cv::IMREAD_GRAYSCALE );
			sensor_msgs::ImagePtr imRightMsg = cv_bridge::CvImage(std_msgs::Header(), "mono8", imRight).toImageMsg();
			imRightMsg->header.stamp = ros::Time(imageTimeList[i]);
			pubRightImage.publish(imRightMsg);


			estimator.inputImage(imageTimeList[i], imLeft, imRight);
			
			Eigen::Matrix<double, 4, 4> pose;
			estimator.getPoseInWorldFrame(pose);
			if(outFile != NULL)
				fprintf (outFile, "%f %f %f %f %f %f %f %f %f %f %f %f \n",pose(0,0), pose(0,1), pose(0,2),pose(0,3),
																	       pose(1,0), pose(1,1), pose(1,2),pose(1,3),
																	       pose(2,0), pose(2,1), pose(2,2),pose(2,3));

			if(hasGt && i < gtPoses.size())
			{
				Matrix4d gtPose = gtPoses[i];
				Quaterniond estQ(pose.block<3,3>(0,0));

				// both VINS (stereo-only) and KITTI GT start at identity frame 0:
				// cumulative translation drift + consecutive relative translation error
				Vector3d est_t = pose.block<3,1>(0,3);
				Vector3d gt_t  = gtPose.block<3,1>(0,3);
				double drift = (est_t - gt_t).norm();
				double rel = 0.0;
				if(i > 0)
				{
					Matrix4d est_prev = est_poses_.back();
					Matrix4d gt_prev  = gt_prev_.back();
					Vector3d rel_e = est_prev.block<3,3>(0,0).transpose() * (est_t - est_prev.block<3,1>(0,3));
					Vector3d rel_g = gt_prev.block<3,3>(0,0).transpose()  * (gt_t  - gt_prev.block<3,1>(0,3));
					rel = (rel_e - rel_g).norm();
				}
				est_poses_.push_back(pose);
				gt_prev_.push_back(gtPose);

				DebugLogger::instance().logAccuracy(static_cast<int>(i), imageTimeList[i],
													pose(0,3), pose(1,3), pose(2,3),
													estQ.x(), estQ.y(), estQ.z(), estQ.w(),
													gtPose(0,3), gtPose(1,3), gtPose(2,3),
													drift, rel);
			}
			
			//cv::imshow("leftImage", imLeft);
			//cv::imshow("rightImage", imRight);
			//cv::waitKey(2);
		}
		else
			break;
	}
	if(outFile != NULL)
		fclose (outFile);
	return 0;
}
