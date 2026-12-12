#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <opencv2/imgcodecs.hpp>
#include "System.h"
#include "FrameMapSnapshot.h"

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: romo_orb vocabulary.txt camera.yaml frames.tsv poses.tsv landmarks.tsv "
                     "[--min-wall-interval-ms number] [--diagnostics prefix] "
                     "[--report-loop-events] [--stream]\n";
        return 2;
    }
    double min_wall_interval_ms = 0.;
    bool report_loop_events = false;
    bool stream = false;
    std::string diagnostics;
    for (int i = 6; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--min-wall-interval-ms" && i + 1 < argc) {
            const std::string value = argv[++i];
            try {
                std::size_t used = 0;
                min_wall_interval_ms = std::stod(value, &used);
                if (used != value.size() || !std::isfinite(min_wall_interval_ms) || min_wall_interval_ms < 0)
                    throw std::invalid_argument("invalid wall interval");
            } catch (const std::exception&) {
                std::cerr << "--min-wall-interval-ms requires a finite nonnegative duration\n";
                return 2;
            }
        } else if (option == "--stream") {
            stream = true;
        } else if (option == "--report-loop-events") {
            report_loop_events = true;
        } else if (option == "--diagnostics" && i + 1 < argc && diagnostics.empty()) {
            diagnostics = argv[++i];
        } else {
            std::cerr << "Unexpected tracker option " << option << '\n';
            return 2;
        }
    }
    cv::setNumThreads(2);
    ORB_SLAM3::System slam(argv[1], argv[2], ORB_SLAM3::System::MONOCULAR, false);
    if (report_loop_events)
        ORB_SLAM3::Verbose::SetTh(ORB_SLAM3::Verbose::VERBOSITY_NORMAL);
    std::ifstream frames(argv[3]);
    std::ofstream poses(argv[4]);
    std::ofstream landmarks(argv[5]);
    std::ofstream updates;
    if (stream) {
        updates.open(std::string(argv[4]) + ".updates.tsv");
        updates << std::setprecision(17);
    }
    if (!frames || !poses || !landmarks)
        throw std::runtime_error("Could not open input or output stream");
    poses << std::setprecision(17);
    landmarks << std::setprecision(11);
    std::ofstream map_events;
    std::ofstream landmark_tracks;
    if (!diagnostics.empty()) {
        map_events.open(diagnostics + ".events.tsv");
        landmark_tracks.open(diagnostics + ".tracks.tsv");
        if (!map_events || !landmark_tracks)
            throw std::runtime_error("Could not open ORB diagnostics output");
        map_events << std::setprecision(17);
        landmark_tracks << std::setprecision(11);
    }
#ifdef ROMO_FRAME_MAP_GENERATIONS
    std::ofstream generations(std::string(argv[4]) + ".generations.tsv");
    if (!generations)
        throw std::runtime_error("Could not open the ORB map generation stream");
    generations << std::setprecision(17);
#endif
    std::ofstream wall_times;
    if (min_wall_interval_ms > 0) {
        wall_times.open(std::string(argv[4]) + ".wall-times.tsv");
        if (!wall_times)
            throw std::runtime_error("Could not open ORB wall pacing timestamps");
        wall_times << std::setprecision(17);
    }
    const auto min_wall_interval = std::chrono::duration<double, std::milli>(min_wall_interval_ms);
    auto last_delivery = std::chrono::steady_clock::time_point();
    auto first_delivery = last_delivery;
    bool have_delivery = false;
    bool mapped = false;
    std::string line;
    auto next = std::chrono::steady_clock::now();
    // The mapper acknowledges a packet when it starts processing it. At most
    // one subsequent TrackMonocular call can then overlap that update.
    std::map<double, int> visits;
    auto publish = [&](int count, int revised) {
        if (!stream) return;
        poses.flush();
        landmarks.flush();
        updates.flush();
        if (!poses || !landmarks || !updates)
            throw std::runtime_error("Could not publish ORB snapshot");
        std::cout << "\nROMO_PACKET " << count << ' ' << revised << std::endl;
    };
    if (stream)
        std::cout << "\nROMO_READY" << std::endl;
    while (std::getline(frames, line)) {
        if (stream && std::cin.get() != '1')
            break;
        const auto first = line.find('\t');
        const auto second = line.find('\t', first + 1);
        if (first == std::string::npos || second == std::string::npos)
            throw std::runtime_error("Expected index, time, and PNG in a TSV row");
        int index = std::stoi(line.substr(0, first));
        double time = std::stod(line.substr(first + 1, second - first - 1));
        if (!std::isfinite(time))
            throw std::runtime_error("Expected a finite frame timestamp");
        const auto path = line.substr(second + 1);
        auto image = cv::imread(path, cv::IMREAD_COLOR);
        if (image.empty())
            throw std::runtime_error("Could not read " + path);
        std::this_thread::sleep_until(next);
        next = std::chrono::steady_clock::now() + std::chrono::milliseconds(33);
        if (min_wall_interval_ms > 0) {
            if (have_delivery)
                std::this_thread::sleep_until(last_delivery + min_wall_interval);
            last_delivery = std::chrono::steady_clock::now();
            if (!have_delivery) {
                first_delivery = last_delivery;
                have_delivery = true;
            }
            const auto elapsed = std::chrono::duration<double>(last_delivery - first_delivery);
            wall_times << index << '\t' << time << '\t' << elapsed.count() << '\n';
        }
        ORB_SLAM3::FrameMapSnapshot snapshot;
        const auto returned_pose = [&] {
            ORB_SLAM3::ScopedFrameMapSnapshot capture(snapshot);
            return slam.TrackMonocular(image, time, {}, path);
        }();
        const auto world_from_camera = (stream || !snapshot.available ? returned_pose : snapshot.world_to_camera).inverse();
        const int state = slam.GetTrackingState();
#ifdef ROMO_FRAME_MAP_GENERATIONS
        generations << index << '\t' << time << '\t' << state << '\t' << snapshot.map_id << '\t'
                    << snapshot.map_generation << '\t' << snapshot.active_reset_generation << '\n';
#endif
        if (map_events.is_open() && slam.MapChanged())
            map_events << index << '\t' << time << '\n';
        if (state != 2) {
            poses << index << '\t' << time << '\t' << state << "\t-1\n";
            publish(0, 0);
            continue;
        }

        int map = -1;
        auto write_landmark = [&](unsigned long id, float x, float y, float z, float u, float v, int octave) {
            landmarks << index << '\t' << map << '\t' << x << '\t' << y << '\t' << z << '\t' << u << '\t' << v << '\n';
            if (landmark_tracks.is_open()) {
                landmark_tracks << index << '\t' << map << '\t' << id << '\t' << x << '\t' << y << '\t'
                                << z << '\t' << u << '\t' << v << '\t' << octave << '\n';
            }
        };
        for (const auto& point : snapshot.points) {
            map = point.map_id;
            write_landmark(point.point_id, point.x, point.y, point.z, point.u, point.v, point.octave);
        }
#ifdef ROMO_FRAME_MAP_GENERATIONS
        if (map >= 0 && map != snapshot.map_id)
            throw std::runtime_error("ORB locked landmark map disagrees with the map generation snapshot");
#endif
        const auto position = world_from_camera.translation();
        const auto q = world_from_camera.unit_quaternion();
        mapped = mapped || map >= 0;
        poses << index << '\t' << time << '\t' << state << '\t' << map << '\t'
              << position.x() << '\t' << position.y() << '\t' << position.z() << '\t'
              << q.x() << '\t' << q.y() << '\t' << q.z() << '\t' << q.w() << '\n';
        // A later local BA can change earlier keyframes. Snapshot their native
        // poses before accepting the next image, retaining the original stream.
        int revised = 0;
        if (stream && map >= 0) {
            for (auto* point : slam.GetTrackedMapPoints()) {
                if (!point) continue;
                auto* active = point->GetMap();
                if (!active || active->GetId() != static_cast<unsigned long>(map)) continue;
                std::unique_lock<std::mutex> lock(active->mMutexMapUpdate);
                for (auto* keyframe : active->GetAllKeyFrames()) {
                    const auto prior = visits.find(keyframe->mTimeStamp);
                    if (prior == visits.end() || keyframe->isBad()) continue;
                    const auto pose = keyframe->GetPoseInverse();
                    const auto p = pose.translation();
                    const auto r = pose.unit_quaternion();
                    updates << index << '\t' << map << '\t' << prior->second << '\t'
                            << p.x() << '\t' << p.y() << '\t' << p.z() << '\t'
                            << r.x() << '\t' << r.y() << '\t' << r.z() << '\t' << r.w() << '\n';
                    ++revised;
                }
                break;
            }
            visits[time] = index;
        }
        publish(snapshot.points.size(), revised);
    }
    if (report_loop_events)
        std::this_thread::sleep_for(std::chrono::seconds(2));
    slam.Shutdown();
    if (!diagnostics.empty() && mapped) {
        slam.SaveTrajectoryEuRoC(diagnostics + ".euroc");
        slam.SaveKeyFrameTrajectoryEuRoC(diagnostics + ".keyframes.euroc");
    }
}
