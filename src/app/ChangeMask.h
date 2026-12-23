#pragma once

// Finds the splats a frame-to-frame image change touches. Each camera's new image
// is compared with its previous one on a coarse grid, changed cells are grown by a
// margin, and a splat is active when its projected footprint overlaps a changed cell
// in any camera. Pinhole cameras only; lens distortion is ignored (the margin covers it).

#include "data/DatasetParser.h"

#include <cstdint>
#include <string>
#include <vector>

namespace spirula {

struct ChangeMaskSettings {
    float threshold = 0.03f;   // per-cell colour difference, 0..1
    int dilate_cells = 3;      // grown around every changed cell
    int cell_px = 8;           // coarse cell width in camera pixels
};

struct SplatGeometry {         // engine space; scales are log
    int64_t n = 0;
    std::vector<float> means;    // [n, 3]
    std::vector<float> quats;    // [n, 4], (w, x, y, z)
    std::vector<float> scales;   // [n, 3]
    std::vector<float> opacities;   // [n], logit; optional, not read by active_splats
};

// Integral image over a camera's changed cells, for O(1) rectangle queries.
struct ChangeGrid {
    int w = 0, h = 0;
    std::vector<uint32_t> integral;   // [(h + 1) * (w + 1)]
};

// [gh, gw, 3] mean colour of each cell, 0..1.
std::vector<float> box_downsample(const uint8_t* rgb, int w, int h, int gw, int gh);

// 1 where a cell, or one within `dilate` cells of it, differs by more than `threshold`.
std::vector<uint8_t> changed_cells(const std::vector<float>& a, const std::vector<float>& b,
                                   int gw, int gh, float threshold, int dilate);

ChangeGrid make_change_grid(const std::vector<uint8_t>& cells, int w, int h);

// Any changed cell under the rectangle, given in cell units and clipped to the grid.
bool grid_touched(const ChangeGrid& grid, float u0, float v0, float u1, float v1);

// Lightens an RGB image where cells changed: solid for `raw` cells, faint for cells
// only in `grown` (the margin). Cell grids are [gh, gw]; the image is w x h.
void draw_change_overlay(std::vector<uint8_t>& rgb, int w, int h, const std::vector<uint8_t>& raw,
                         const std::vector<uint8_t>& grown, int gw, int gh);

// True when `post` can be driven by this module: one pinhole camera per input image.
bool change_mask_supported(const PostSplitCameras& post, size_t image_count);

// active[i] = 1 when splat i's footprint touches a changed cell in any camera.
std::vector<uint8_t> active_splats(const SplatGeometry& geo, const PostSplitCameras& post,
                                   const std::vector<ChangeGrid>& grids);

class ChangeMask {
public:
    ChangeMask(const PostSplitCameras& post, const ChangeMaskSettings& settings);

    // Records a frame's images as the baseline the next update() compares against.
    void observe(const std::vector<std::string>& image_paths);

    // Compares the images with the last ones seen and records them. Throws when an
    // image cannot be read. `changed`, when given, receives the changed cell count.
    std::vector<uint8_t> update(const std::vector<std::string>& image_paths,
                                const SplatGeometry& geo, int64_t* changed = nullptr);

    // The first camera's image with the last update()'s changed cells drawn on it.
    // False when there was no update yet or the image cannot be read.
    bool preview(const std::string& image_path, std::vector<uint8_t>& rgb, int& w, int& h) const;

private:
    std::vector<std::vector<float>> load(const std::vector<std::string>& paths) const;

    const PostSplitCameras& _post;
    ChangeMaskSettings _s;
    std::vector<int> _gw, _gh;
    std::vector<std::vector<float>> _prev;
    std::vector<uint8_t> _raw0, _grown0;   // first camera, last update()
};

}  // namespace spirula
