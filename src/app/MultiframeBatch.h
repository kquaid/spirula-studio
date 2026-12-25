#pragma once

// Multiframe batch: frame N's trained splats seed frame N+1, which refines
// them for a few iterations with the splat count and order frozen. Frames
// live in sibling folders <root>/<n> and share the first frame's cameras.
// Each frame ends as <output>/ply/frame_<n>.ply and <output>/sog/frame_<n>.sog.

#include "app/TrainerCore.h"

#include <functional>
#include <string>
#include <vector>

namespace spirula {

struct MultiframeSettings {
    int first_frame = -1;            // -1: the opened folder's number
    int last_frame = -1;             // -1: every consecutive folder present
    int frame_iterations = 100;      // for every frame after the first
    float lr_scale = 1.0f;           // on the rates the first frame ended at, held constant
    float motion_lr_scale = 1.0f;    // extra, for positions and rotations only
    bool freeze_appearance = true;   // PPISP and bilateral grid stop learning after frame 1
    bool pause_regularizers = false;  // per-splat colour, SH and shape terms off after frame 1
    bool freeze_unchanged = true;    // only splats touching a changed image area train
    float change_threshold = 0.08f;  // render-vs-image colour error that counts as wrong, 0..1
    int change_margin = 3;           // pixels grown around every wrong pixel
    bool recycle_spare = true;       // move spare splats onto the worst-fitting ones
    float spare_opacity = 0.05f;     // splats at or below this opacity are spare
    float recycle_fraction = 0.05f;  // most splats relocated in one round
    int recycle_every = 10;          // steps between rounds
    std::string output_dir;          // empty: <root>/multiframe_out
};

struct MultiframeFrame {
    int number = 0;       // the folder name read as a number: "0007" is 7
    std::string folder;   // the folder as spelled on disk
};

struct MultiframeHooks {
    // A frame's engine is set up; engine_mutex is held. Viewer uploads go here.
    std::function<void(int frame, int index, int total)> engine_ready;
    // A frame's PLY is on disk and its SOG is queued.
    std::function<void(int frame, int index, int total)> frame_done;
};

// The folder name as a frame number, or -1 when it is not one.
int multiframe_frame_number(const std::string& folder_name);

// The frames to run, in order, found by scanning `root` for numeric folder
// names, so "0000" and "0" both work; `name_width` breaks a tie between two
// spellings. Throws on a missing folder in a range, or the first of an open run.
std::vector<MultiframeFrame> multiframe_frames(const std::string& root, int first, int last,
                                               size_t name_width = 0);

// The config every frame after the first trains with.
TrainConfig multiframe_refine_config(const TrainConfig& base, const MultiframeSettings& m);

// Relocation inside the frame: every few steps the dead splats are moved onto
// active ones, the way normal training reuses them, without adding any.
void multiframe_recycle_config(TrainConfig& c, const MultiframeSettings& m);

// Closes relocation early in a frame, so what it moved has time to settle.
void multiframe_recycle_window(TrainConfig& c, int start_step, int frame_iterations);

// Runs the batch on `s`, which has parsed the first frame's folder but not
// set up its engine. Returns early, without that frame's outputs, when
// s.stop_requested is set. Throws on a missing frame or file.
void run_multiframe(TrainerSession& s, const MultiframeSettings& m,
                    const MultiframeHooks& hooks, const TrainerCallbacks& cb);

}  // namespace spirula
