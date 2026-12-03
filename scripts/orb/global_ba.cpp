// Fixed-intrinsics, monocular global BA for exported ORB track observations.
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <ceres/version.h>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

struct Reprojection {
    double fx, fy, cx, cy, u, v, weight;

    template <typename T>
    bool operator()(const T* camera, const T* point, T* residuals) const {
        T local[3];
        ceres::AngleAxisRotatePoint(camera, point, local);
        for (int i = 0; i < 3; ++i)
            local[i] += camera[i + 3];
        // Keep bad proposals finite and penalize points behind a camera.
        const T z = local[2] > T(1e-5) ? local[2] : T(1e-5);
        residuals[0] = T(weight) * (T(fx) * local[0] / z + T(cx - u));
        residuals[1] = T(weight) * (T(fy) * local[1] / z + T(cy - v));
        residuals[2] = T(weight * 1000) * (z - local[2]);
        return true;
    }
};

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    std::ifstream input(argv[1]);
    int nc, np, no, scale_camera, scale_axis;
    double fx, fy, cx, cy;
    if (!(input >> nc >> np >> no >> scale_camera >> scale_axis >> fx >> fy >> cx >> cy) ||
        nc < 3 || np < 1 || no < 1 || scale_camera <= 0 || scale_camera >= nc || scale_axis < 3 || scale_axis > 5)
        return 2;
    std::vector<std::array<double, 6>> cameras(nc);
    std::vector<std::array<double, 3>> points(np);
    for (auto& camera : cameras)
        for (auto& v : camera)
            if (!(input >> v)) return 2;
    for (auto& point : points)
        for (auto& v : point)
            if (!(input >> v)) return 2;
    ceres::Problem problem;
    auto* loss = new ceres::HuberLoss(2.0);
    for (int i = 0; i < no; ++i) {
        int camera, point;
        double u, v, weight;
        if (!(input >> camera >> point >> u >> v >> weight) || camera < 0 || camera >= nc || point < 0 || point >= np)
            return 2;
        auto* cost = new ceres::AutoDiffCostFunction<Reprojection, 3, 6, 3>(
            new Reprojection{fx, fy, cx, cy, u, v, weight});
        problem.AddResidualBlock(cost, loss, cameras[camera].data(), points[point].data());
    }
    problem.SetParameterBlockConstant(cameras.front().data());
#if CERES_VERSION_MAJOR > 2 || (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 1)
    problem.SetManifold(cameras[scale_camera].data(), new ceres::SubsetManifold(6, {scale_axis}));
#else
    problem.SetParameterization(cameras[scale_camera].data(), new ceres::SubsetParameterization(6, {scale_axis}));
#endif
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::SPARSE_SCHUR;
    options.max_num_iterations = 100;
    options.num_threads = 1;
    options.function_tolerance = 1e-9;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    std::cout << summary.FullReport() << '\n';
    if (!summary.IsSolutionUsable())
        return 1;
    std::ofstream output(argv[2]);
    output << std::setprecision(17);
    for (const auto& camera : cameras) {
        for (const auto v : camera) output << v << ' ';
        output << '\n';
    }
    for (const auto& point : points)
        output << point[0] << ' ' << point[1] << ' ' << point[2] << '\n';
    return !output;
}
