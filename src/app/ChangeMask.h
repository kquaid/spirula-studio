#pragma once

// Finds the splats whose image error a new frame exposes. Each camera's render of
// the current splats is compared per pixel with the new frame's image; wrong pixels
// are grown by a few pixels, and a splat is active when its projected footprint
// touches a wrong pixel in any camera. Pinhole cameras only.

#include "data/DatasetParser.h"

#include <cstdint>
#include <string>
#include <vector>

namespace spirula {

struct ChangeMaskSettings {
    float threshold = 0.05f;   // mean channel difference that counts as wrong, 0..1
    int margin_px = 3;         // grown around every wrong pixel
};

struct SplatGeometry {         // engine space; scales are log
    int64_t n = 0;
    std::vector<float> means;    // [n, 3]
    std::vector<float> quats;    // [n, 4], (w, x, y, z)
    std::vector<float> scales;   // [n, 3]
    std::vector<float> opacities;   // [n], logit
};

// Integral image over a camera's wrong pixels, for O(1) rectangle queries.
struct ChangeGrid {
    int w = 0, h = 0;
    std::vector<uint32_t> integral;   // [(h + 1) * (w + 1)]
};

// 1 where `render` and `gt` (float, [h, w, channels], 0..1) differ by more than
// `threshold` on average over the colour channels. `linear` renders are put through the sRGB curve first.
std::vector<uint8_t> error_mask(const float* render, const float* gt, int w, int h, int channels,
                                float threshold, bool linear);

ChangeGrid make_change_grid(const std::vector<uint8_t>& mask, int w, int h);

// Any marked pixel under the rectangle, clipped to the grid.
bool grid_touched(const ChangeGrid& grid, float u0, float v0, float u1, float v1);

// Every pixel within `margin` pixels (a square) of a marked one.
std::vector<uint8_t> grow_mask(const std::vector<uint8_t>& mask, int w, int h, int margin);

// Lightens an RGB image where `raw` is set (solid) or only `grown` is (faint).
void draw_change_overlay(std::vector<uint8_t>& rgb, int w, int h, const std::vector<uint8_t>& raw,
                         const std::vector<uint8_t>& grown, int mw, int mh);

// True when `post` can be driven by this module: one pinhole camera per input image.
bool change_mask_supported(const PostSplitCameras& post, size_t image_count);

class ChangeMask {
public:
    ChangeMask(const PostSplitCameras& post, const ChangeMaskSettings& settings);

    // Starts a frame: caches each splat's position and covariance, clears the active set.
    void begin(const SplatGeometry& geo);

    // A second camera to keep for preview, besides the first; call after begin().
    void set_extra_preview(size_t cam) { _shots[1].cam = (int64_t)cam; }

    // Adds one camera's error. Returns the wrong-pixel count before growing.
    int64_t add_camera(size_t cam, const float* render, const float* gt, int w, int h,
                       int channels, bool linear);

    const std::vector<uint8_t>& active() const { return _active; }

    // Side by side: a camera's render, then its image with the wrong pixels drawn on
    // it. Slot 0 is the first camera, 1 the extra one. False when that camera was not
    // added or the image cannot be read.
    bool preview(int slot, const std::string& image_path, std::vector<uint8_t>& rgb, int& w,
                 int& h) const;

private:
    const PostSplitCameras& _post;
    ChangeMaskSettings _s;
    int64_t _n = 0;
    std::vector<float> _splat;   // [n, 9]: position, then xx xy xz yy yz zz
    std::vector<uint8_t> _active;
    struct Shot {
        int64_t cam = -1;
        int w = 0, h = 0;
        std::vector<uint8_t> raw, grown;
        std::vector<uint8_t> render;   // [h, w, 3]
    };
    Shot _shots[2];
};

}  // namespace spirula
