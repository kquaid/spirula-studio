#include "app/ChangeMask.h"
#include "app/MultiframeBatch.h"

#include "checkpoint/SogWriter.h"
#include "checkpoint/SplatPly.h"
#include "core/AtomicFile.h"
#include "external/miniz.h"
#include "i18n/catalog/Log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>

namespace spirula {
namespace {

namespace fs = std::filesystem;
namespace lmsg = spirula::i18n::msg::log;

std::string lfmt(const i18n::Msg& m, std::initializer_list<i18n::Arg> a) {
    return i18n::format(m, a);
}

std::string frame_file(int n, const char* ext) {
    char name[48];
    std::snprintf(name, sizeof name, "frame_%06d.%s", n, ext);
    return name;
}

// SOG encoding is host-only and takes longer than a short frame trains, so it
// runs beside the next frame. Two jobs wait at most; submit() blocks beyond that.
class SogExporter {
public:
    explicit SogExporter(TrainerSession& s) : _s(s), _thread([this] { run(); }) {}
    ~SogExporter() { finish(); }

    void submit(fs::path ply, fs::path sog) {
        std::unique_lock<std::mutex> lk(_mu);
        _room.wait(lk, [&] { return _jobs.size() < 2; });
        _jobs.push_back({std::move(ply), std::move(sog)});
        _work.notify_one();
    }

    bool pending() {
        std::lock_guard<std::mutex> lk(_mu);
        return !_jobs.empty() || _active;
    }

    void finish() {
        {
            std::lock_guard<std::mutex> lk(_mu);
            _closed = true;
        }
        _work.notify_all();
        if (_thread.joinable()) _thread.join();
    }

private:
    struct Job {
        fs::path ply, sog;
    };

    void run() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(_mu);
                _work.wait(lk, [&] { return _closed || !_jobs.empty(); });
                if (_jobs.empty()) return;
                job = std::move(_jobs.front());
                _jobs.pop_front();
                _active = true;
                _room.notify_all();
            }
            convert(job);
            std::lock_guard<std::mutex> lk(_mu);
            _active = false;
        }
    }

    void convert(const Job& job) {
        try {
            const auto t0 = std::chrono::steady_clock::now();
            const SplatCloud cloud = read_splat_ply(job.ply.string(), true);
            const SogStats stats = write_sog(cloud, job.sog.string());
            const double secs = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            char mb[32], s[32];
            std::snprintf(mb, sizeof mb, "%.1f", (double)stats.bytes / (1024.0 * 1024.0));
            std::snprintf(s, sizeof s, "%.1f", secs);
            _s.log(lfmt(lmsg::sog_saved, {job.sog.string(), mb, s}));
        } catch (const std::exception& e) {
            _s.log(lfmt(lmsg::sog_failed, {e.what()}));
        }
    }

    TrainerSession& _s;
    std::mutex _mu;
    std::condition_variable _work, _room;
    std::deque<Job> _jobs;
    bool _closed = false;
    bool _active = false;
    std::thread _thread;   // last: starts once the rest exists
};

// Mean PSNR over the first and last few steps, to see whether a frame starts
// rough and ends well, and whether the ends fall frame over frame.
void log_quality(TrainerSession& s, int frame, const std::vector<float>& psnr) {
    const size_t w = std::min<size_t>(10, psnr.size() / 2);
    if (w == 0) return;
    auto mean = [&](size_t from) {
        double sum = 0;
        for (size_t i = from; i < from + w; i++) sum += psnr[i];
        return sum / (double)w;
    };
    char head[32], tail[32];
    std::snprintf(head, sizeof head, "%.2f", mean(0));
    std::snprintf(tail, sizeof tail, "%.2f", mean(psnr.size() - w));
    s.log(lfmt(lmsg::mf_frame_quality, {(long long)frame, head, tail}));
}

// The live splats' placement, for working out which ones a change touches.
// Caller holds engine_mutex.
SplatGeometry capture_geometry() {
    SplatGeometry g;
    const int64_t cap = engine_get_max_num_splats();
    g.n = engine_get_cur_num_splats();
    g.means.resize((size_t)cap * 3);
    g.quats.resize((size_t)cap * 4);
    g.scales.resize((size_t)cap * 3);
    g.opacities.resize((size_t)cap);
    std::vector<float>& opacities = g.opacities;
    std::vector<float> dc((size_t)cap * 3);
    auto view = [](std::vector<float>& v, std::vector<int64_t> shape) -> TorchTensorView {
        return {(uint64_t)(uintptr_t)v.data(), (uint32_t)sizeof(float), std::move(shape)};
    };
    engine_copy_splats_to_host(view(g.means, {cap, 3}), view(g.quats, {cap, 4}),
                               view(g.scales, {cap, 3}), view(opacities, {cap, 1}),
                               view(dc, {cap, 3}), TorchTensorView{0, (uint32_t)sizeof(float), {}});
    g.means.resize((size_t)g.n * 3);
    g.quats.resize((size_t)g.n * 4);
    g.scales.resize((size_t)g.n * 3);
    g.opacities.resize((size_t)g.n);
    return g;
}

// Renders every camera with the current splats against the new frame's images and
// feeds each pair to `mask`. Returns the wrong pixels over all cameras.
int64_t measure_errors(TrainerSession& s, ChangeMask& mask) {
    int64_t wrong = 0;
    const int sh_deg = s.cur_step.load() / std::max(s.cfg.sh_degree_warmup_every, 1);
    const EngineStepConfig step_cfg = build_step_config(s.cfg, s.st, s.cur_step.load());
    std::vector<float> render, gt;
    for (size_t c = 0; c < s.ds.image_filenames.size(); c++) {
        std::lock_guard<std::mutex> lk(s.engine_mutex);
        engine_preview_forward((int)c, s.cfg.primitive, sh_deg, s.cfg.packed, true, step_cfg, 0, nullptr);
        const auto shape = engine_get_render_rgb_shape();
        const int64_t B = std::get<0>(shape), H = std::get<1>(shape), W = std::get<2>(shape),
                      C = std::get<3>(shape);
        if (B != 1 || H <= 0 || W <= 0 || C < 3) continue;
        const size_t len = (size_t)(H * W * C);
        render.resize(len);
        gt.resize(len);
        auto view = [&](std::vector<float>& v) {
            return TorchTensorView{(uint64_t)(uintptr_t)v.data(), (uint32_t)sizeof(float), {B, H, W, C}};
        };
        const TorchTensorView none{0, 0, {}};
        engine_copy_render_to_host(view(render), none, none, none, none);
        engine_copy_gt_rgb_to_host(view(gt));
        wrong += mask.add_camera(c, render.data(), gt.data(), (int)W, (int)H, (int)C, false);
        if (s.stop_requested.load()) break;
    }
    return wrong;
}

// Best effort: a missing preview is not worth stopping a batch for.
void write_png(const fs::path& path, const std::vector<uint8_t>& rgb, int w, int h) {
    size_t len = 0;
    void* png = tdefl_write_image_to_png_file_in_memory(rgb.data(), w, h, 3, &len);
    if (!png) return;
    std::ofstream(path, std::ios::binary).write((const char*)png, (std::streamsize)len);
    mz_free(png);
}

// Lifts the freeze mask however the batch ends.
struct MaskGuard {
    TrainerSession& s;
    bool on = false;
    ~MaskGuard() {
        if (!on) return;
        std::lock_guard<std::mutex> lk(s.engine_mutex);
        engine_set_active_splats(nullptr, 0);
    }
};

void check_frame_files(const TrainerSession& s, int n) {
    for (const auto* files : {&s.ds.image_filenames, &s.ds.depth_filenames, &s.ds.normal_filenames})
        for (const std::string& f : *files)
            if (!f.empty() && !fs::exists(f))
                throw std::runtime_error(lfmt(lmsg::mf_err_file_missing, {(long long)n, f}));
}

}  // namespace

int multiframe_frame_number(const std::string& name) {
    if (name.empty() || name.size() > 9) return -1;
    for (char c : name)
        if (c < '0' || c > '9') return -1;
    return std::stoi(name);
}

std::vector<MultiframeFrame> multiframe_frames(const std::string& root, int first, int last,
                                               size_t name_width) {
    std::map<int, fs::path> found;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(root, ec)) {
        std::error_code dir_ec;
        if (!entry.is_directory(dir_ec)) continue;
        const std::string name = entry.path().filename().string();
        const int n = multiframe_frame_number(name);
        if (n < 0) continue;
        auto it = found.find(n);
        if (it == found.end() ||
            (name.size() == name_width && it->second.filename().string().size() != name_width))
            found[n] = entry.path();
    }
    auto missing = [&](int n) {
        std::string name = std::to_string(n);
        if (name.size() < name_width) name.insert(0, name_width - name.size(), '0');
        return lfmt(lmsg::mf_err_frame_missing, {(fs::path(root) / name).string()});
    };

    std::vector<MultiframeFrame> frames;
    if (last >= 0) {
        for (int n = first; n <= last; n++) {
            auto it = found.find(n);
            if (it == found.end()) throw std::runtime_error(missing(n));
            frames.push_back({n, it->second.string()});
        }
    } else {
        for (int n = first;; n++) {
            auto it = found.find(n);
            if (it == found.end()) break;
            frames.push_back({n, it->second.string()});
        }
    }
    if (frames.empty()) throw std::runtime_error(missing(first));
    return frames;
}

TrainConfig multiframe_refine_config(const TrainConfig& base, const MultiframeSettings& m) {
    TrainConfig c = base;
    c.num_iterations = std::max(1, m.frame_iterations);
    c.resume.clear();
    c.init_ply.clear();
    c.init_ply_add_points = false;
    c.steps_per_save = 0;
    c.save_sog = false;
    // No growth, relocation or MCMC noise: the count and every splat's index stay put.
    // Not 0: refine_every <= 0 makes the hard size clip run on every step.
    c.refine_every = 1 << 28;
    c.noise_lr = 0.0f;
    c.noise_lr_final = 0.0f;
    // The first frame spreads these over its run; hold the average so a later
    // frame is restrained just as much, whatever its step number.
    c.opacity_reg_decay_power = 0.0f;
    c.scale_reg_decay_power = 0.0f;
    if (c.pca_reg_refresh_every <= 0) c.pca_reg_refresh_every = std::max(base.refine_every, 1);
    c.sh_degree_warmup_every = 0;
    c.progressive_resolution = false;
    if (m.freeze_appearance) {
        // The per-camera corrections stay applied as learned but stop moving.
        c.bilagrid_adagrad_lr = c.bilagrid_adagrad_depth_lr = c.bilagrid_adagrad_normal_lr = 0.0f;
        c.ppisp_adagrad_lr = 0.0f;
        c.bilagrid_lr = c.bilagrid_depth_lr = c.bilagrid_normal_lr = c.ppisp_lr = 0.0f;
        c.bilagrid_lr_final = c.bilagrid_depth_lr_final = 0.0f;
        c.bilagrid_normal_lr_final = c.ppisp_lr_final = 0.0f;
    }
    if (m.pause_regularizers) {
        // Adam makes even a tiny steady gradient a full-rate step, so on a settled
        // splat these would drag it the same way every frame.
        c.dc_reg = c.sh_reg = c.erank_reg = c.erank_reg_s3 = 0.0f;
        c.scale_regularization_weight = 0.0f;
    }
    // Start from where the first frame's schedule ended, not where it began:
    // the initial position rate is 80 times higher and re-heats a settled model.
    auto ended = [](float initial, const std::optional<float>& final_rate) {
        return final_rate.has_value() && *final_rate > 0.0f ? *final_rate : initial;
    };
    const float k = std::max(m.lr_scale, 0.0f);
    const float motion = k * std::max(m.motion_lr_scale, 0.0f);
    c.means_lr = ended(base.means_lr, base.means_lr_final) * motion;
    c.means_lr_final = c.means_lr;
    c.scales_lr = ended(base.scales_lr, base.scales_lr_final) * k;
    c.scales_lr_final = c.scales_lr;
    c.quats_lr *= motion;
    c.opacities_lr *= k;
    c.features_dc_lr *= k;
    c.features_sh_lr *= k;
    c.features_sb_lr *= k;
    return c;
}

void multiframe_recycle_config(TrainConfig& c, const MultiframeSettings& m) {
    c.refine_every = std::max(1, m.recycle_every);
    c.refine_start_iter = 0;
    c.refine_stop_iter = 1 << 28;
    c.refine_stop_num_iter = 0;
    c.use_revised_densification = true;
    c.dead_criterion = "opacity";   // spare = at or below min_opacity
    c.min_opacity = std::clamp(m.spare_opacity, 0.005f, 0.5f);
    c.max_split_fraction = std::clamp(m.recycle_fraction, 0.0005f, 0.5f);
}

void multiframe_recycle_window(TrainConfig& c, int start_step, int frame_iterations) {
    c.refine_stop_iter = start_step + std::min(std::max(frame_iterations, 1) / 2, 200);
    c.refine_stop_num_iter = 1 << 30;   // else the window stays open to the last step
}

void run_multiframe(TrainerSession& s, const MultiframeSettings& m,
                    const MultiframeHooks& h, const TrainerCallbacks& cb) {
    fs::path opened = fs::absolute(s.cfg.data).lexically_normal();
    if (!opened.has_filename()) opened = opened.parent_path();
    const int opened_n = multiframe_frame_number(opened.filename().string());
    if (opened_n < 0)
        throw std::runtime_error(lfmt(lmsg::mf_err_folder_name, {opened.filename().string()}));
    const fs::path root = opened.parent_path();

    const std::vector<MultiframeFrame> frames =
        multiframe_frames(root.string(), m.first_frame >= 0 ? m.first_frame : opened_n, m.last_frame,
                          opened.filename().string().size());
    const int total = (int)frames.size();
    const fs::path out = m.output_dir.empty() ? root / "multiframe_out" : fs::path(m.output_dir);
    fs::create_directories(out / "ply");
    fs::create_directories(out / "sog");
    s.out_dir_override = (out / "run").string();
    s.log(lfmt(lmsg::mf_batch_start, {(long long)total, (long long)frames.front().number,
                                      (long long)frames.back().number, out.string()}));

    TrainConfig refine = multiframe_refine_config(s.cfg, m);
    s.cfg.save_sog = false;   // each frame is exported here, not by train()
    SogExporter exporter(s);

    std::unique_ptr<ChangeMask> change;
    MaskGuard mask{s};
    if (m.freeze_unchanged) {
        if (s.cfg.quantization_level != 0) {
            s.log(lmsg::mf_freeze_off_quant.get());
        } else if (!change_mask_supported(s.post, s.ds.image_filenames.size())) {
            s.log(lmsg::mf_freeze_off_cameras.get());
        } else {
            ChangeMaskSettings cs;
            cs.threshold = m.change_threshold;
            cs.margin_px = std::max(m.change_margin, 0);
            change.reset(new ChangeMask(s.post, cs));
        }
    }
    const bool recycle = change && m.recycle_spare;
    if (recycle) multiframe_recycle_config(refine, m);
    else refine.opacity_reg = 0.0f;   // nothing would revive a splat it fades out
    const int idle_every = 1 << 28;   // relocation never comes due
    fs::path current = opened;
    int done = 0;
    std::mt19937 rng{std::random_device{}()};
    for (int i = 0; i < total; i++) {
        const int n = frames[(size_t)i].number;
        const fs::path dir = fs::path(frames[(size_t)i].folder).lexically_normal();
        if (dir != current) {
            s.rebase_dataset(current.string(), dir.string());
            current = dir;
        }
        check_frame_files(s, n);
        s.log(lfmt(lmsg::mf_frame_start, {(long long)n, (long long)(i + 1), (long long)total}));
        {
            std::lock_guard<std::mutex> lk(s.engine_mutex);
            // The engine is set up once. Later frames only swap the images: the
            // splats, optimizer moments and appearance state carry straight over.
            if (i == 0) {
                s.setup_engine();
            } else {
                s.setup_data_manager();
            }
            if (h.engine_ready) h.engine_ready(n, i, total);
        }
        if (i == 0) {
            std::error_code ec;
            fs::copy_file(out / "run" / "scene_transform.json", out / "scene_transform.json",
                          fs::copy_options::overwrite_existing, ec);
        } else {
            // The step counter keeps running so Adam's bias correction and every
            // step-keyed schedule continue where the last frame stopped.
            s.start_step = s.cur_step.load();
            s.cfg.num_iterations = s.start_step + std::max(1, m.frame_iterations);
            if (recycle) multiframe_recycle_window(s.cfg, s.start_step, m.frame_iterations);
        }

        if (change && i > 0) {
            SplatGeometry geo;
            {
                std::lock_guard<std::mutex> lk(s.engine_mutex);
                geo = capture_geometry();
            }
            change->begin(geo);
            // A second preview from a different camera each frame.
            const size_t cams = s.ds.image_filenames.size();
            size_t extra = 0;
            if (cams > 1) {
                extra = std::uniform_int_distribution<size_t>(1, cams - 1)(rng);
                change->set_extra_preview(extra);
            }
            const int64_t wrong = measure_errors(s, *change);
            std::vector<uint8_t> active = change->active();
            int64_t sources = 0;
            for (uint8_t a : active) sources += a;
            s.log(lfmt(lmsg::mf_wrong_pixels, {(long long)n, (long long)wrong}));
            if (recycle) {
                // Spare splats join the active set so a relocated one trains.
                const float sp = std::clamp(m.spare_opacity, 0.005f, 0.5f);
                const float dead = std::log(sp / (1.0f - sp));
                int64_t spare = 0;
                for (int64_t k = 0; k < geo.n; k++)
                    if (geo.opacities[(size_t)k] <= dead) { active[(size_t)k] = 1; spare++; }
                s.log(lfmt(lmsg::mf_spare_splats, {(long long)n, (long long)spare}));
            }
            int64_t trained = 0;
            for (uint8_t a : active) trained += a;
            // Relocation needs something to split from; with no active source it stays off.
            s.cfg.refine_every = (recycle && sources > 0) ? refine.refine_every : idle_every;
            {
                std::lock_guard<std::mutex> lk(s.engine_mutex);
                engine_set_active_splats(active.data(), geo.n);
                mask.on = true;
            }
            char pct[32];
            std::snprintf(pct, sizeof pct, "%.1f", 100.0 * (double)trained / (double)std::max<int64_t>(geo.n, 1));
            s.log(lfmt(lmsg::mf_active_splats, {(long long)n, (long long)trained, (long long)geo.n, pct}));

            std::vector<uint8_t> shot;
            int pw = 0, ph = 0;
            if (change->preview(0, s.ds.image_filenames[0], shot, pw, ph)) {
                fs::create_directories(out / "change_preview");
                write_png(out / "change_preview" / frame_file(n, "png"), shot, pw, ph);
            }
            if (extra > 0 && change->preview(1, s.ds.image_filenames[extra], shot, pw, ph)) {
                // Its own folder, so the first camera's images still play as a sequence.
                const fs::path name = fs::path(frame_file(n, "png")).stem();
                fs::path file = name;
                file += "_";
                file += fs::path(s.ds.image_filenames[extra]).stem();
                file += ".png";
                fs::create_directories(out / "change_preview_random");
                write_png(out / "change_preview_random" / file, shot, pw, ph);
            }
        }

        std::vector<float> psnr;
        double relocated = 0;
        TrainerCallbacks frame_cb = cb;
        frame_cb.on_step = [&](const TrainerProgress& p) {
            if (cb.on_step) cb.on_step(p);
            const auto it = p.losses.find("psnr");
            if (it != p.losses.end()) psnr.push_back(it->second);
            const auto moved = p.losses.find("num_relocated");
            if (moved != p.losses.end()) relocated += moved->second;
        };
        s.train(frame_cb);
        if (s.stop_requested.load()) break;
        log_quality(s, n, psnr);
        if (recycle && i > 0)
            s.log(lfmt(lmsg::mf_recycled, {(long long)n, (long long)std::llround(relocated)}));

        const fs::path tmp = out / "tmp";
        {
            std::lock_guard<std::mutex> lk(s.engine_mutex);
            fs::remove_all(tmp);
            fs::create_directories(tmp);
            engine_save_checkpoint(tmp.string(), false, s.cur_step.load(),
                                   s.cfg.background_export_height, true);
        }
        const fs::path ply = out / "ply" / frame_file(n, "ply");
        replace_file(tmp / "splat.ply", ply);
        fs::remove_all(tmp);
        exporter.submit(ply, out / "sog" / frame_file(n, "sog"));
        done++;
        s.log(lfmt(lmsg::mf_frame_done, {(long long)n, ply.string()}));
        if (h.frame_done) h.frame_done(n, i, total);

        if (i == 0) {
            s.cfg = refine;
            s.write_config_json = false;
        }
        s.cfg.data = current.string();
    }

    if (exporter.pending()) s.log(lmsg::mf_sog_waiting.get());
    exporter.finish();
    s.log(done == total ? lfmt(lmsg::mf_batch_done, {(long long)done})
                        : lfmt(lmsg::mf_batch_stopped, {(long long)done, (long long)total}));
}

}  // namespace spirula
