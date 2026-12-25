#include "app/MultiframeBatch.h"

#include <cstdio>
#include <filesystem>
#include <string>

namespace fs = std::filesystem;

namespace {
int failures = 0;

void check(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", message); ++failures; }
}

template <class F>
bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

void frame_numbers() {
    using spirula::multiframe_frame_number;
    check(multiframe_frame_number("0") == 0, "0 is frame 0");
    check(multiframe_frame_number("12") == 12, "12 is frame 12");
    check(multiframe_frame_number("007") == 7, "leading zeros still parse");
    check(multiframe_frame_number("") == -1, "empty is not a frame");
    check(multiframe_frame_number("anim") == -1, "words are not frames");
    check(multiframe_frame_number("1a") == -1, "mixed is not a frame");
    check(multiframe_frame_number("1234567890") == -1, "too long to be a frame");
}

void frame_discovery() {
    const fs::path root = fs::temp_directory_path() / "multiframe_batch_test";
    fs::remove_all(root);
    for (int n : {0, 1, 2, 4}) fs::create_directories(root / std::to_string(n));
    fs::create_directories(root / "notes");

    const auto all = spirula::multiframe_frames(root.string(), 0, -1);
    check(all.size() == 3 && all.front().number == 0 && all.back().number == 2,
          "open-ended run stops at the first gap");
    const auto from1 = spirula::multiframe_frames(root.string(), 1, -1);
    check(from1.size() == 2 && from1.front().number == 1, "open-ended run starts where asked");
    const auto range = spirula::multiframe_frames(root.string(), 1, 2);
    check(range.size() == 2 && range.back().number == 2, "an explicit range is honoured");
    check(throws([&] { spirula::multiframe_frames(root.string(), 0, 4); }),
          "a gap inside an explicit range stops the batch");
    check(throws([&] { spirula::multiframe_frames(root.string(), 9, -1); }),
          "a missing first frame stops the batch");
    check(throws([&] { spirula::multiframe_frames(root.string(), 3, 1); }),
          "an inverted range runs nothing and is refused");
    fs::remove_all(root);
}

void padded_folders() {
    const fs::path root = fs::temp_directory_path() / "multiframe_padded_test";
    fs::remove_all(root);
    for (const char* name : {"0000", "0001", "0002", "0004"}) fs::create_directories(root / name);

    const auto all = spirula::multiframe_frames(root.string(), 0, -1, 4);
    check(all.size() == 3 && all[2].number == 2, "padded folders are found by their number");
    check(fs::path(all[1].folder).filename() == "0001", "the folder keeps its on-disk spelling");
    const auto range = spirula::multiframe_frames(root.string(), 1, 2, 4);
    check(range.size() == 2 && fs::path(range[0].folder).filename() == "0001",
          "an explicit range is indexed by folder number");
    check(throws([&] { spirula::multiframe_frames(root.string(), 0, 3, 4); }),
          "a gap in padded folders stops the batch");

    fs::create_directories(root / "7");
    fs::create_directories(root / "0007");
    const auto wide = spirula::multiframe_frames(root.string(), 7, 7, 4);
    check(wide.size() == 1 && fs::path(wide[0].folder).filename() == "0007",
          "when a number has two spellings the opened folder's width wins");
    const auto narrow = spirula::multiframe_frames(root.string(), 7, 7, 1);
    check(narrow.size() == 1 && fs::path(narrow[0].folder).filename() == "7",
          "and so does a narrower one");
    fs::remove_all(root);
}

void refine_config() {
    TrainConfig base;
    base.num_iterations = 30000;
    base.refine_every = 100;
    base.noise_lr = 160.0f;
    base.noise_lr_final = 1.6f;
    base.steps_per_save = 2000;
    base.save_sog = true;
    base.progressive_resolution = true;
    base.sh_degree_warmup_every = 1000;
    base.init_ply = "x.ply";

    spirula::MultiframeSettings m;
    m.frame_iterations = 100;
    m.lr_scale = 0.5f;
    const TrainConfig c = spirula::multiframe_refine_config(base, m);

    check(c.num_iterations == 100, "frames run the chosen iteration count");
    check(c.refine_every >= (1 << 20), "growth and relocation never come due");
    check(c.refine_every > 0, "and 0 is not used, which would clip splats every step");
    check(c.noise_lr == 0.0f && c.noise_lr_final == 0.0f, "MCMC noise is off");
    check(c.opacity_reg == base.opacity_reg && c.scale_reg == base.scale_reg,
          "size and opacity stay restrained");
    check(c.opacity_reg_decay_power == 0.0f && c.scale_reg_decay_power == 0.0f,
          "and the restraint does not fade as the step counter grows");
    check(c.steps_per_save == 0 && !c.save_sog, "the batch saves frames itself");
    check(!c.progressive_resolution && c.sh_degree_warmup_every == 0, "no step-keyed ramps");
    check(c.init_ply.empty(), "frames seed from the previous frame, not a file");
    check(c.means_lr == *base.means_lr_final * 0.5f, "rates start where the first frame's schedule ended");
    check(c.scales_lr == *base.scales_lr_final * 0.5f, "scales too");
    check(c.opacities_lr == base.opacities_lr * 0.5f, "rates that never decayed are just scaled");
    check(c.means_lr_final.has_value() && *c.means_lr_final == c.means_lr, "means rate does not decay");
    check(c.scales_lr_final.has_value() && *c.scales_lr_final == c.scales_lr, "scales rate does not decay");
    check(c.bilagrid_adagrad_lr == 0.0f && c.ppisp_adagrad_lr == 0.0f, "appearance correction stops learning");
    check(c.bilagrid_lr_final.has_value() && *c.bilagrid_lr_final == 0.0f &&
              c.ppisp_lr_final.has_value() && *c.ppisp_lr_final == 0.0f,
          "and no schedule lifts a frozen rate back up");
    check(c.dc_reg == base.dc_reg && c.sh_reg == base.sh_reg && c.erank_reg == base.erank_reg,
          "colour and shape regularizers stay on by default");
    check(base.refine_every == 100 && base.num_iterations == 30000, "the first frame's config is untouched");
    check(base.dc_reg > 0.0f && base.bilagrid_adagrad_lr > 0.0f, "and so are its regularizers and appearance rates");

    spirula::MultiframeSettings paused = m;
    paused.pause_regularizers = true;
    const TrainConfig p = spirula::multiframe_refine_config(base, paused);
    check(p.dc_reg == 0.0f && p.sh_reg == 0.0f && p.erank_reg == 0.0f, "they can be paused");

    spirula::MultiframeSettings fast = m;
    fast.motion_lr_scale = 4.0f;
    const TrainConfig f = spirula::multiframe_refine_config(base, fast);
    check(f.means_lr == c.means_lr * 4.0f && f.quats_lr == c.quats_lr * 4.0f,
          "the motion scale lifts positions and rotations");
    check(f.opacities_lr == c.opacities_lr && f.scales_lr == c.scales_lr,
          "and nothing else");

    spirula::MultiframeSettings keep = m;
    keep.freeze_appearance = false;
    keep.pause_regularizers = false;
    const TrainConfig k = spirula::multiframe_refine_config(base, keep);
    check(k.bilagrid_adagrad_lr == base.bilagrid_adagrad_lr && k.dc_reg == base.dc_reg,
          "both can be switched off to compare");
}

void recycling() {
    TrainConfig base;
    spirula::MultiframeSettings m;
    m.recycle_every = 10;
    m.recycle_fraction = 0.02f;
    TrainConfig c = spirula::multiframe_refine_config(base, m);
    check(c.refine_every >= (1 << 20), "relocation is off until recycling asks for it");
    spirula::multiframe_recycle_config(c, m);
    check(c.refine_every == 10, "recycling relocates on the chosen cadence");
    check(c.refine_stop_iter >= (1 << 20) && c.refine_stop_num_iter == 0 && c.refine_start_iter == 0,
          "and the step counter, far past a normal run's, never closes the window");
    check(c.use_revised_densification && c.dead_criterion == "opacity", "dead means faded, as the host reads it");
    check(c.max_split_fraction == 0.02f, "the round is capped");
    spirula::multiframe_recycle_window(c, 30000, 100);
    check(c.refine_stop_iter == 30050 && c.refine_stop_num_iter >= (1 << 20),
          "relocation closes halfway through a short frame");
    spirula::multiframe_recycle_window(c, 30000, 2000);
    check(c.refine_stop_iter == 30200, "and after 200 steps of a long one");
    m.spare_opacity = 0.05f;
    spirula::multiframe_recycle_config(c, m);
    check(c.min_opacity == 0.05f, "spare splats are the ones at or below the chosen opacity");
    m.recycle_fraction = 5.0f;
    spirula::multiframe_recycle_config(c, m);
    check(c.max_split_fraction <= 0.5f, "an absurd cap is clamped");
}

void rebase() {
    spirula::TrainerSession s;
    const fs::path root = fs::temp_directory_path() / "mf_rebase";
    s.cfg.data = (root / "0").string();
    s.ds.image_filenames = {(root / "0" / "images" / "a.png").string()};
    s.ds.depth_filenames = {(root / "0" / "depths" / "a.png").string(), ""};
    s.ds.normal_filenames = {(root / "0" / "normals" / "a.png").string()};
    s.rebase_dataset((root / "0").string(), (root / "5").string());
    check(s.ds.image_filenames[0] == (root / "5" / "images" / "a.png").string(), "images move to the new frame");
    check(s.ds.depth_filenames[0] == (root / "5" / "depths" / "a.png").string(), "depths move too");
    check(s.ds.depth_filenames[1].empty(), "a camera without a depth file stays without");
    check(s.ds.normal_filenames[0] == (root / "5" / "normals" / "a.png").string(), "normals move too");
    check(s.cfg.data == (root / "5").string(), "cfg.data follows the frame");
    check(throws([&] { s.rebase_dataset((root / "0").string(), (root / "6").string()); }),
          "paths no longer under the old folder are refused");
}
}  // namespace

int main() {
    frame_numbers();
    frame_discovery();
    padded_folders();
    refine_config();
    recycling();
    rebase();
    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::printf("multiframe_batch_test: ok\n");
    return 0;
}
